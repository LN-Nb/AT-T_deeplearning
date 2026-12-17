#                                           #Finetuning Model pour AT&T Dataset.#

## Nous allons utiliser un modèle pré-entraîné et l'adapter aux textes du dataset AT&T.

# Pour cela, nous allons suivre les étapes suivantes :

# 1. Charger le dataset AT&T.
# 2. Préparer les données pour le modèle.
# 3. Charger un modèle pré-entraîné.
# 4. Finetuner le modèle sur le dataset AT&T.
# 5. Évaluer les performances du modèle.

#!pip install spacy
#python -m spacy download en_core_web_sm
#!pip install pandas
#!pip install transformers
#!pip install datasets
#!pip install 'accelerate>=1.1.0'
#!pip install tiktoken
#!conda install sentencepiece -y
#!conda install protobuf -y

import os
import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)

from spacy.lang.en.stop_words import STOP_WORDS
import en_core_web_sm

from sklearn.model_selection import train_test_split
import sentencepiece


from transformers import EarlyStoppingCallback


## I.a Charger le dataset AT&T
data = pd.read_csv("https://full-stack-bigdata-datasets.s3.eu-west-3.amazonaws.com/Deep+Learning/project/spam.csv", encoding="latin-1")
pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_rows', None)
data.head(1)
## I.b Prétraitement du dataset

duplicate = data[data["v2"].duplicated(keep=False)].sort_values("v2")

# drop columns with answers
data = data.loc[:, ~data.columns.str.contains('^Unnamed')]
data.head(1)

before = data.shape[0]
print(before)
data = data.drop_duplicates()
data.head(1)
after = data.shape[0]
print(after)
print("Lignes supprimées :", before - after)

# Taking only label and sms
msg = data[['v1', 'v2']]
print(msg.head(1))

# Compter le nombre de messages spam et ham
print(msg['v1'].value_counts())
msg = msg.rename(columns={"v1": "label", "v2": "text"})
msg["text_raw"] = msg["text"]

# Vérification des valeurs manquantes
print(msg.isnull().sum())

# Verification des doublons
print(msg.duplicated().sum())

# Load the English NLP model and define stop words
nlp = en_core_web_sm.load()
stop_words = nlp.Defaults.stop_words

# Remove all non alpha numeric characters except whitespaces
msg['text'] = msg['text'] .apply(lambda x:''.join(ch for ch in x if ch.isalnum() or ch== " "))

# remove stop words
msg['text'] = msg['text'].apply(lambda x: " ".join([token.lemma_ for token in nlp(x) if (token.lemma_ not in stop_words)]))

## II. Preprocessing des données

### II.a Paramètres de configuration

# ============================================================
# DATA
# ============================================================

DATASET_PATH = (
    "/teamspace/studios/this_studio/data/spam.csv"
)

OUTPUT_DIR = (
    "/teamspace/studios/this_studio/Nico/results"
)

MODEL_DIR = (
    "/teamspace/studios/this_studio/Nico/results/model/"
    "at&tBERTa"
)

# ============================================================
# MODEL PARAMETERS
# ============================================================

MAX_LENGTH = 256

BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2

LEARNING_RATE = 2e-5
NUM_EPOCHS = 8

SEUIL_PREDICTION = 0.5


# ============================================================
# MODEL
# ============================================================

CHECKPOINT = "microsoft/deberta-v3-small"

# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    CHECKPOINT
)
print(tokenizer.name_or_path)      # Dépôt ou chemin utilisé
print(type(tokenizer).__name__)   
print(tokenizer.tokenize("Exemple de texte à tokeniser."))

### II.a Conversion du dataframe en version HF

# ============================================================
# CONVERSION PANDAS -> HUGGING FACE DATASET
# ============================================================

msg = Dataset.from_pandas(
    msg,
    preserve_index=False,
)

### II.b data split
msg = msg.class_encode_column("label")
label_names = msg.features["label"].names

id2label = {
    index: label
    for index, label in enumerate(label_names)
}

label2id = {
    label: index
    for index, label in enumerate(label_names)
}

# 80 % entraînement, 10 % validation, 10 % test
splits = msg.train_test_split(
    test_size=0.20, stratify_by_column="label", seed=42
)
val_test = splits["test"].train_test_split(
    test_size=0.50, stratify_by_column="label", seed=42
)
train, validation, test = splits["train"], val_test["train"], val_test["test"]
print(label_names)

# export csv
test_raw = test.to_pandas()[["label", "text_raw"]].rename(
    columns={"text_raw": "text"}
)
print(test_raw.shape)
test_raw.to_csv("test_split_raw.csv", index=False)
print("CSV exporté avec succès.")
### II.c Tokenization
def tokenize_function(batch):
    tokens = tokenizer( 
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

    tokens["labels"] = batch["label"]

    return tokens
train_tokenized = train.map(
    tokenize_function, batched=True, remove_columns=["text"]
)
validation_tokenized = validation.map(
    tokenize_function, batched=True, remove_columns=["text"]
)
test_tokenized = test.map(
    tokenize_function, batched=True, remove_columns=["text"]
)

### II.d Data Collator

# ============================================================
### Le padding dynamique évite de forcer toutes les phrases à avoir exactement MAX_LENGTH tokens.
# ============================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

## III. Configuration du modèle et de l'entrainement
model = AutoModelForSequenceClassification.from_pretrained(
    CHECKPOINT,
    num_labels=len(label_names),
    problem_type="single_label_classification",
    id2label=id2label,
    label2id=label2id,
    dtype=torch.float32,
)


# ============================================================
# MÉTRIQUES
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    spam_id = label2id["spam"]

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision_spam": precision_score(labels, predictions, pos_label=spam_id, zero_division=0),
        "recall_spam": recall_score(labels, predictions, pos_label=spam_id, zero_division=0),
        "f1_spam": f1_score(labels, predictions, pos_label=spam_id, zero_division=0),
    }

# ============================================================
# ARGUMENTS D'ENTRAÎNEMENT
# ============================================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    eval_strategy="epoch",
    save_strategy="epoch",

    logging_strategy="steps",
    logging_steps=100,

    learning_rate=LEARNING_RATE,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

    num_train_epochs=NUM_EPOCHS,

    weight_decay=0.01,

    warmup_steps=0.10,
    lr_scheduler_type="cosine",

    load_best_model_at_end=True,

    metric_for_best_model="f1_spam",
    greater_is_better=True,

    save_total_limit=2,

    fp16=False,
    bf16=True,

    report_to="none",
)

# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=validation_tokenized,
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=2,
            early_stopping_threshold=0.001,
        )
    ],
)

## IV. Entrainement
print("training processing...")
trainer.train()
print("training done.")

## .IV Évaluation et sauvegarde du modèle

# ============================================================
# ÉVALUATION FINALE SUR LE TEST SET
# ============================================================

resultats_test = trainer.evaluate(
    test_tokenized
)

print()
print("=" * 60)
print("RÉSULTATS SUR LE TEST SET")
print("=" * 60)

for nom_metrique, valeur in resultats_test.items():
    print(f"{nom_metrique}: {valeur}")

# ============================================================
# SAUVEGARDE DU MODÈLE ET DU TOKENIZER
# ============================================================

trainer.save_metrics("test", resultats_test)
trainer.save_model(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

pd.DataFrame({
    "label_id": range(len(label_names)),
    "label": label_names,
}).to_csv(
    os.path.join(MODEL_DIR, "labels_mapping.csv"),
    index=False,
    encoding="utf-8-sig",
)

print()
print("Checkpoint retenu :", trainer.state.best_model_checkpoint)
print("F1 validation :", trainer.state.best_metric)
print("Résultats sur le test set :", resultats_test)
print(f"Modèle sauvegardé dans : {MODEL_DIR}")