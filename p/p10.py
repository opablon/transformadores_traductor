from pickle import load, dump, HIGHEST_PROTOCOL
from numpy.random import shuffle
#from keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from tensorflow import convert_to_tensor, int64
 
from numpy import savetxt
 
class PrepareDataset:
	def __init__(self, **kwargs):
		super(PrepareDataset, self).__init__(**kwargs)
		self.n_sentences = 100  # Number of sentences to include in the dataset
		self.train_split = 0.9  # Ratio of the training data split
		self.val_split = 0.1  # Ratio of the validation data split
 
	# Fit a tokenizer
	def create_tokenizer(self, dataset):
		tokenizer = Tokenizer()
		tokenizer.fit_on_texts(dataset)
 
		return tokenizer
 
	def find_seq_length(self, dataset):
		return max(len(seq.split()) for seq in dataset)
 
	def find_vocab_size(self, tokenizer, dataset):
		tokenizer.fit_on_texts(dataset)
 
		return len(tokenizer.word_index) + 1
    
	def encode_pad(self, dataset, tokenizer, seq_length):
		x = tokenizer.texts_to_sequences(dataset)
		x = pad_sequences(x, maxlen = seq_length, padding = 'post')
		x = convert_to_tensor(x, dtype = int64)
		return x
 
	def save_tokenizer(self, tokenizer, name):
		with open(name + '_tokenizer.pkl', 'wb') as handle:
			dump(tokenizer, handle, protocol = HIGHEST_PROTOCOL)

	def __call__(self, filename, **kwargs):
		# Load a clean dataset
		clean_dataset = load(open(filename, 'rb'))
 
		# Reduce dataset size
		dataset = clean_dataset[:self.n_sentences, :]
 
		# Include start and end of string tokens
        # El token <START> fue reemplazado por <SOS> debido a 
        # una recomendación de Ivan March 1, 2023 at 2:01 pm #
        # en https://machinelearningmastery.com/training-the-transformer-model/
		for i in range(dataset[:, 0].size):
			dataset[i, 0] = "<SOS> " + dataset[i, 0] + " <EOS>"
			dataset[i, 1] = "<SOS> " + dataset[i, 1] + " <EOS>"
 
		# Random shuffle the dataset
		#shuffle(dataset)
 
		# Split the dataset
		train = dataset[:int(self.n_sentences * self.train_split)]
		test = dataset[int(self.n_sentences * (1 - self.val_split)):]
		
        # Prepare tokenizer for the encoder input
		enc_tokenizer = self.create_tokenizer(train[:, 0])
		enc_seq_length = self.find_seq_length(train[:, 0])
		enc_vocab_size = self.find_vocab_size(enc_tokenizer, train[:, 0])
 
		# Encode and pad the input sequences
		trainX = enc_tokenizer.texts_to_sequences(train[:, 0])
		trainX = pad_sequences(trainX, maxlen=enc_seq_length, padding='post')
		trainX = convert_to_tensor(trainX, dtype=int64)
 
		# Prepare tokenizer for the decoder input
		dec_tokenizer = self.create_tokenizer(train[:, 1])
        # Abajo, la modificación + 1 al final de la siguiente línea 
        # esta en Ivan March 5, 2023 at 12:48 pm # de 
        # https://machinelearningmastery.com/training-the-transformer-model/
		dec_seq_length = self.find_seq_length(train[:, 1]) #+ 1 
		dec_vocab_size = self.find_vocab_size(dec_tokenizer, train[:, 1])
 
		# Encode and pad the input sequences
		trainY = dec_tokenizer.texts_to_sequences(train[:, 1])
		trainY = pad_sequences(trainY, maxlen=dec_seq_length, padding='post')
		trainY = convert_to_tensor(trainY, dtype=int64)
 
		# Save the encoder tokenizer
		self.save_tokenizer(enc_tokenizer, 'enc')
 
		# Save the decoder tokenizer
		self.save_tokenizer(dec_tokenizer, 'dec')
 
		# Save the testing dataset into a text file
		savetxt('test_dataset.txt', test, fmt='%s')
     
		return trainX, trainY, train, enc_seq_length, dec_seq_length, enc_vocab_size, dec_vocab_size
    
def main():
    # Prepare the training data
    dataset = PrepareDataset()
    trainX, trainY, train_orig, enc_seq_length, dec_seq_length, enc_vocab_size, dec_vocab_size = dataset('ing-esp.pkl')
 
    print(train_orig[0, 0], '\n', trainX[0, :])

if __name__ == "__main__":
    main()
