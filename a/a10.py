import matplotlib.pyplot as plt
import tensorflow as tf
# the dataset objects from Lesson 03
from a3b import make_dataset, format_dataset #train_ds, val_ds
# the building block functions from Lesson 08
from a8 import transformer
# the learning rate schedule, loss, and accuracy functions from Lesson 09
from a9 import CustomSchedule, masked_loss, masked_accuracy
import pickle
from tensorflow.keras.layers import TextVectorization
from a5 import PositionalEmbedding
import os

# load text data and vectorizer weights
with open("vectorize.pickle", "rb") as fp:
    data = pickle.load(fp)

train_pairs = data["train"]
val_pairs = data["val"]
test_pairs = data["test"] # not used

eng_vectorizer = data["eng_v"]
fra_vectorizer = data["fra_v"]

train_ds = make_dataset(train_pairs)
val_ds = make_dataset(val_pairs)

# Create and train the model
seq_len = 20
num_layers = 4
num_heads = 8
key_dim = 128
ff_dim = 512
dropout = 0.01
vocab_size_en = len(eng_vectorizer.get_vocabulary())
vocab_size_fr = len(fra_vectorizer.get_vocabulary())
model = transformer(num_layers, num_heads, seq_len, key_dim, ff_dim,
                    vocab_size_en, vocab_size_fr, dropout)
lr = CustomSchedule(key_dim)
optimizer = tf.keras.optimizers.Adam(lr, beta_1=0.9, beta_2=0.98, epsilon=1e-9)
model.compile(loss=masked_loss, optimizer=optimizer, metrics=[masked_accuracy])
# Load the trained model
custom_objects = {"PositionalEmbedding": PositionalEmbedding,
                  "CustomSchedule": CustomSchedule,
                  "masked_loss": masked_loss,
                  "masked_accuracy": masked_accuracy}
if os.path.exists("eng-fra-transformer.keras"):
    with tf.keras.utils.custom_object_scope(custom_objects):
        model = tf.keras.models.load_model("eng-fra-transformer.keras")
epochs = 1
history = model.fit(train_ds, epochs=epochs, validation_data=val_ds)

# Save the trained model
model.save("eng-fra-transformer.keras")
# Plot the loss and accuracy history
fig, axs = plt.subplots(2, figsize=(6, 8), sharex=True)
fig.suptitle('Traininig history')
x = list(range(1, epochs+1))
axs[0].plot(x, history.history["loss"], alpha=0.5, label="loss")
axs[0].plot(x, history.history["val_loss"], alpha=0.5, label="val_loss")
axs[0].set_ylabel("Loss")
axs[0].legend(loc="upper right")
axs[1].plot(x, history.history["masked_accuracy"], alpha=0.5, label="acc")
axs[1].plot(x, history.history["val_masked_accuracy"], alpha=0.5, label="val_acc")
axs[1].set_ylabel("Accuracy")
axs[1].set_xlabel("Epoch")
axs[1].legend(loc="lower right")
plt.show()
