import random
from collections import defaultdict

class BigramLanguageModel:

    def __init__(self):
        self.bigram_counts = defaultdict(lambda: defaultdict(int))
        self.unigram_counts = defaultdict(int)
        self.vocab = set()

    def train(self, corpus_file):

        with open(corpus_file, "r", encoding="utf-8") as f:
            sentences = f.readlines()

        for sentence in sentences:

            tokens = ["<s>"] + sentence.strip().split() + ["</s>"]

            for i in range(len(tokens)-1):

                w1 = tokens[i]
                w2 = tokens[i+1]

                self.bigram_counts[w1][w2] += 1
                self.unigram_counts[w1] += 1

                self.vocab.add(w1)
                self.vocab.add(w2)

    def bigram_prob(self, w1, w2):

        if self.unigram_counts[w1] == 0:
            return 0

        return self.bigram_counts[w1][w2] / self.unigram_counts[w1]

    def sentence_probability(self, sentence):

        tokens = ["<s>"] + sentence.lower().split() + ["</s>"]

        prob = 1

        for i in range(len(tokens)-1):

            w1 = tokens[i]
            w2 = tokens[i+1]

            p = self.bigram_prob(w1, w2)

            if p == 0:
                return 0

            prob *= p

        return prob

    def generate_sentence(self, max_length=15):

        word = "<s>"
        sentence = []

        while word != "</s>" and len(sentence) < max_length:

            next_words = list(self.bigram_counts[word].keys())

            if not next_words:
                break

            probabilities = []

            for w in next_words:
                probabilities.append(self.bigram_prob(word, w))

            word = random.choices(next_words, probabilities)[0]

            if word != "</s>":
                sentence.append(word)

        return " ".join(sentence)


if __name__ == "__main__":

    model = BigramLanguageModel()

    model.train("corpus.txt")

    test_sentence = input("\nNhập câu cần tính xác suất: ")

    prob = model.sentence_probability(test_sentence)

    print("Câu kiểm tra:", test_sentence)
    print("Xác suất:", prob)

    print("\nSinh câu mới:")

    for i in range(5):
        print("-", model.generate_sentence())