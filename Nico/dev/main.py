# ============================================================
# Fine-tuning CamemBERTav2 -> DiagAutoBERT
# Classification NLP multi-label de symptômes automobiles
# ============================================================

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
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)


# ============================================================
# PARAMÈTRES
# ============================================================

CHECKPOINT = "almanach/camembertav2-base"

DATASET_PATH = (
    "/teamspace/studios/this_studio/"
    "nlp_garage_dataset_complet_v2.csv"
)

OUTPUT_DIR = (
    "/teamspace/studios/this_studio/"
    "diagautoBERT_results_2"
)

MODEL_DIR = (
    "/teamspace/studios/this_studio/"
    "diagautoBERT_model_2"
)

# MAX_LENGTH = 196
# BATCH_SIZE = 16
# LEARNING_RATE = 2e-5
# NUM_EPOCHS = 4
# SEUIL_PREDICTION = 0.50

MAX_LENGTH = 256

BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2

LEARNING_RATE = 2e-5
NUM_EPOCHS = 8

SEUIL_PREDICTION = 0.5

# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    CHECKPOINT
)


# ============================================================
# CHARGEMENT DU DATASET
# ============================================================

dataset_df = pd.read_csv(
    DATASET_PATH,
    encoding="utf-8-sig",
)

print("Colonnes disponibles :")
print(dataset_df.columns.tolist())

print()
print("Répartition des splits :")
print(dataset_df["split"].value_counts())

print()
print("Exemple de labels :")
print(dataset_df["labels"].head())


# ============================================================
# PRÉPARATION DES LABELS MULTI-LABELS
# ============================================================

dataset_df["labels_list"] = dataset_df["labels"].apply(
    lambda texte: texte.split(";")
)

train_df = dataset_df[
    dataset_df["split"] == "train"
].copy()

validation_df = dataset_df[
    dataset_df["split"] == "validation"
].copy()

test_df = dataset_df[
    dataset_df["split"] == "test"
].copy()

print()
print(f"Train      : {len(train_df)}")
print(f"Validation : {len(validation_df)}")
print(f"Test       : {len(test_df)}")


# Le MultiLabelBinarizer apprend la liste des 50 labels
# uniquement sur le train afin d'éviter toute fuite de données.
mlb = MultiLabelBinarizer()

train_labels = mlb.fit_transform(
    train_df["labels_list"]
)

validation_labels = mlb.transform(
    validation_df["labels_list"]
)

test_labels = mlb.transform(
    test_df["labels_list"]
)

label_names = list(mlb.classes_)

print()
print(f"Nombre de labels : {len(label_names)}")

print()
print("Exemples de labels :")
print(label_names[:10])


# Le Trainer attend une colonne "labels".
# Elle doit contenir un vecteur float de taille 50.
train_df["labels_vector"] = list(
    train_labels.astype(np.float32)
)

validation_df["labels_vector"] = list(
    validation_labels.astype(np.float32)
)

test_df["labels_vector"] = list(
    test_labels.astype(np.float32)
)


# ============================================================
# CONVERSION PANDAS -> HUGGING FACE DATASET
# ============================================================

train_dataset = Dataset.from_pandas(
    train_df,
    preserve_index=False,
)

validation_dataset = Dataset.from_pandas(
    validation_df,
    preserve_index=False,
)

test_dataset = Dataset.from_pandas(
    test_df,
    preserve_index=False,
)


# ============================================================
# TOKENISATION
# ============================================================

def tokenize_function(batch):
    tokens = tokenizer(
        batch["texte_client"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

    tokens["labels"] = batch["labels_vector"]

    return tokens


train_tokenized = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=train_dataset.column_names,
)

validation_tokenized = validation_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=validation_dataset.column_names,
)

test_tokenized = test_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=test_dataset.column_names,
)


# ============================================================
# COLLATOR
# Le padding dynamique évite de forcer toutes les phrases
# à avoir exactement MAX_LENGTH tokens.
# ============================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ============================================================
# MODÈLE MULTI-LABEL
# ============================================================

id2label = {
    index: label
    for index, label in enumerate(label_names)
}

label2id = {
    label: index
    for index, label in enumerate(label_names)
}

model = AutoModelForSequenceClassification.from_pretrained(
    CHECKPOINT,
    num_labels=len(label_names),
    problem_type="multi_label_classification",
    id2label=id2label,
    label2id=label2id,
)


# ============================================================
# MÉTRIQUES
# ============================================================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_metrics(eval_pred):
    logits, labels = eval_pred

    probabilites = sigmoid(logits)

    predictions = (
        probabilites >= SEUIL_PREDICTION
    ).astype(int)

    return {
        "f1_micro": f1_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "precision_micro": precision_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        ),
        "recall_micro": recall_score(
            labels,
            predictions,
            average="micro",
            zero_division=0,
        ),
    }


# ============================================================
# ARGUMENTS D'ENTRAÎNEMENT
# ============================================================

# training_args = TrainingArguments(
#     output_dir=OUTPUT_DIR,

#     eval_strategy="epoch",
#     save_strategy="epoch",

#     logging_strategy="steps",
#     logging_steps=100,

#     learning_rate=LEARNING_RATE,

#     per_device_train_batch_size=BATCH_SIZE,
#     per_device_eval_batch_size=BATCH_SIZE,

#     num_train_epochs=NUM_EPOCHS,

#     weight_decay=0.01,

#     load_best_model_at_end=True,

#     metric_for_best_model="f1_micro",
#     greater_is_better=True,

#     save_total_limit=2,

#     fp16=torch.cuda.is_available(),

#     report_to="none",
# )
from transformers import EarlyStoppingCallback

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

    warmup_ratio=0.10,
    lr_scheduler_type="cosine",

    load_best_model_at_end=True,

    metric_for_best_model="f1_micro",
    greater_is_better=True,

    save_total_limit=2,

    fp16=torch.cuda.is_available(),

    report_to="none",
)

# ============================================================
# TRAINER
# ============================================================

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_tokenized,
#     eval_dataset=validation_tokenized,
#     data_collator=data_collator,
#     processing_class=tokenizer,
#     compute_metrics=compute_metrics,
# )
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

# ============================================================
# ENTRAÎNEMENT
# ============================================================

trainer.train()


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
print(f"Modèle sauvegardé dans : {MODEL_DIR}")

