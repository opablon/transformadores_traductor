import pickle
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
# the dataset objects from Lesson 03
from a3b import make_dataset #test_pairs, eng_vectorizer, fra_vectorizer
# the positional embedding layer from Lesson 05
from a5 import PositionalEmbedding
# the learning rate schedule, loss, and accuracy functions from Lesson 09
from a9 import CustomSchedule, masked_loss, masked_accuracy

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

# Load the trained model
custom_objects = {"PositionalEmbedding": PositionalEmbedding,
                  "CustomSchedule": CustomSchedule,
                  "masked_loss": masked_loss,
                  "masked_accuracy": masked_accuracy}
with tf.keras.utils.custom_object_scope(custom_objects):
    model = tf.keras.models.load_model("eng-fra-transformer.keras")
# training parameters used
seq_len = 20
vocab_size_en = len(eng_vectorizer.get_vocabulary())
vocab_size_fr = len(fra_vectorizer.get_vocabulary())
def translate(sentence):
    """Create the translated sentence"""
    enc_tokens = eng_vectorizer([sentence])
    lookup = list(fra_vectorizer.get_vocabulary())
    start_sentinel, end_sentinel = "[start]", "[end]"
    output_sentence = [start_sentinel]
    # generate the translated sentence word by word
    for i in range(seq_len):
        vector = fra_vectorizer([" ".join(output_sentence)])
        assert vector.shape == (1, seq_len+1)
        dec_tokens = vector[:, :-1]
        assert dec_tokens.shape == (1, seq_len)
        pred = model([enc_tokens, dec_tokens])
        assert pred.shape == (1, seq_len, vocab_size_fr)
        word = lookup[np.argmax(pred[0, i, :])]
        output_sentence.append(word)
        if word == end_sentinel:
            break
    return output_sentence

# Para probar translate
test_count = 1
for n in range(test_count):
    english_sentence, french_sentence = random.choice(test_pairs)
   #english_sentence, french_sentence = random.choice(train_pairs)
    translated = translate(english_sentence)
    print(f"Test {n}:")
    print(f"{english_sentence}")
    print(f"== {french_sentence}")
    print(f"-> {' '.join(translated)}")
    print()
