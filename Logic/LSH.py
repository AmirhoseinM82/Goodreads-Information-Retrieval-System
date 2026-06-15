#release/logic/LSH.py
import numpy as np
import itertools
import random
import json

class MinHashLSH:
    def __init__(self, documents, num_hashes):
        """
        Initialize the MinHashLSH

        Parameters
        ----------
        documents : list of str
            The input documents for similarity analysis.
        num_hashes : int
            Number of hashes for mini-hashing.
        """
        self.documents = documents
        self.num_hashes = num_hashes
        self.shingles_sets = []
        self.vocab = {}

    def shingle_document(self, document, k=2):
        """
        Convert a document into a set of shingles.

        Parameters
        ----------
        document : str
            The input document.
        k : int
            The size of each shingle.

        Returns
        ----------
        set
            A set of shingles.
        """
        shingles = set()
        words = str(document).lower().split()
        for i in range(len(words) - k + 1):
            shingle = " ".join(words[i:i+k])
            shingles.add(shingle)
        return shingles

    def build_characteristic_matrix(self):
        """
        Build the characteristic matrix representing the presence of shingles in documents.

        Returns
        ----------
        numpy.ndarray
            The binary characteristic matrix.
        """
        self.shingles_sets = [self.shingle_document(doc, k=2) for doc in self.documents]
        
        # ساخت واژه‌نامه (Vocabulary) از تمام shingle های یکتا
        unique_shingles = set()
        for s_set in self.shingles_sets:
            unique_shingles.update(s_set)
            
        unique_shingles = list(unique_shingles)
        self.vocab = {shingle: idx for idx, shingle in enumerate(unique_shingles)}
        
        num_shingles = len(unique_shingles)
        num_docs = len(self.documents)
        
        matrix = np.zeros((num_shingles, num_docs), dtype=np.int8)
        
        for doc_idx, s_set in enumerate(self.shingles_sets):
            for shingle in s_set:
                shingle_idx = self.vocab[shingle]
                matrix[shingle_idx, doc_idx] = 1
                
        return matrix

    def min_hash_signature(self):
        """
        Perform Min-Hashing to generate hash signatures for documents.

        Returns
        ----------
        numpy.ndarray
            The Min-Hash signatures matrix.
        """
        matrix = self.build_characteristic_matrix()
        num_shingles, num_docs = matrix.shape
        
        signature = np.full((self.num_hashes, num_docs), np.inf)
        
        # تولید توابع درهم‌ساز (Hash functions) به فرم h(x) = (a*x + b) % c
        # که در آن c یک عدد اول بزرگتر یا مساوی num_shingles است
        c = 4294967311 # یک عدد اول بزرگ
        np.random.seed(42)
        a = np.random.randint(1, c, size=self.num_hashes)
        b = np.random.randint(0, c, size=self.num_hashes)
        
        for r in range(num_shingles):
            # محاسبه مقادیر هش برای سطر r
            hash_values = (a * r + b) % c
            
            # پیدا کردن داکیومنت‌هایی که در این سطر مقدار 1 دارند
            docs_with_shingle = np.where(matrix[r, :] == 1)[0]
            
            for doc_idx in docs_with_shingle:
                # به‌روزرسانی امضا با حداقل مقدار هش
                signature[:, doc_idx] = np.minimum(signature[:, doc_idx], hash_values)
                
        return signature

    def lsh_buckets(self, signature, bands=10, rows_per_band=10):
        """
        Group documents into Locality-Sensitive Hashing (LSH) buckets based on Min-Hash signatures.

        Parameters
        ----------
        signature : numpy.ndarray
            Min-Hash signatures for documents.
        bands : int
            Number of bands for LSH.
        rows_per_band : int
            Number of rows per band.

        Returns
        ----------
        dict
            A dictionary mapping bucket IDs to lists of document indices.
        """
        buckets = {}
        num_docs = signature.shape[1]
        
        for band_idx in range(bands):
            start_row = band_idx * rows_per_band
            end_row = start_row + rows_per_band
            
            for doc_idx in range(num_docs):
                # استخراج بخش مربوط به این باند برای داکیومنت فعلی
                band_signature = tuple(signature[start_row:end_row, doc_idx])
                
                # برای جلوگیری از تداخل بین باندهای مختلف، اندیس باند را به هش اضافه می‌کنیم
                bucket_id = hash((band_idx, band_signature))
                
                if bucket_id not in buckets:
                    buckets[bucket_id] = []
                
                # اضافه کردن داکیومنت به سطل (بدون تکرار)
                if doc_idx not in buckets[bucket_id]:
                    buckets[bucket_id].append(doc_idx)
                    
        return buckets

    def perform_lsh(self):
        """
        Perform the entire Locality-Sensitive Hashing (LSH) process.

        Returns
        ----------
        dict
            A dictionary mapping bucket IDs to lists of document indices.
        """
        num_bands = 25
        signature = self.min_hash_signature()
        ans = self.lsh_buckets(signature, num_bands, self.num_hashes//num_bands)
        return ans

    def jaccard_score(self, first_set, second_set):
        """
        Calculate jaccard score for two sets.

        Parameters
        ----------
        first_set : set
            Set of first shingled document.
        second_set : set
            Set of second shingled document.

        Returns
        ----------
        float
            Jaccard score.
        """
        intersection = len(first_set.intersection(second_set))
        union = len(first_set.union(second_set))
        if union == 0:
            return 0.0
        return intersection / union

    def jaccard_similarity_test(self, buckets, all_documents):
        """
        Test your near duplicate detection code based on jaccard similarity.

        Parameters
        ----------
        buckets : dict
            A dictionary mapping bucket IDs to lists of document indices.
        all_documents : list
            The input documents for similarity analysis.
        """
        correct_near_duplicates = 0
        all_near_duplicates = 0

        for bucket_id in buckets.keys():
            docs_in_this_bucket = buckets[bucket_id]
            unique_doc_ids = set(docs_in_this_bucket)
            if len(unique_doc_ids) > 1:
                combinations = list(itertools.combinations(unique_doc_ids, 2))
                for comb in combinations:
                    all_near_duplicates += 1

                    first_doc_id = comb[0]
                    second_doc_id = comb[1]

                    first_shingled_doc = self.shingle_document(all_documents[first_doc_id], 2)
                    second_shingled_doc = self.shingle_document(all_documents[second_doc_id], 2)

                    near_duplicated_jaccard_score = self.jaccard_score(first_shingled_doc, second_shingled_doc)
                    current_score = 0

                    for _ in range(5):
                        random_doc_id = first_doc_id
                        while random_doc_id == first_doc_id or random_doc_id == second_doc_id:
                            random_doc_id = random.randint(0, len(all_documents) - 1)
                        random_shingled_doc = self.shingle_document(all_documents[random_doc_id], 2)

                        random_jaccard_score = self.jaccard_score(first_shingled_doc, random_shingled_doc)

                        if near_duplicated_jaccard_score > random_jaccard_score:
                            current_score += 1

                    if current_score == 5:
                        correct_near_duplicates += 1

        # a good score is around 0.8
        print("your final score in near duplicate detection:", correct_near_duplicates / all_near_duplicates)



def main():
    # Load fake data
    try:
        with open('LSHFakeData.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("LSHFakeData.json not found. Please ensure the file is in the same directory.")
        return

    # Extract descriptions as the documents corpus
    # Each 'descriptions' is a list with one string element
    documents = [doc['descriptions'][0] for doc in data]

    # Initialize MinHashLSH
    # Assuming num_bands=25 from perform_lsh(), and choosing a compatible num_hashes
    # e.g., 25 bands * 4 rows_per_band = 100 hashes
    num_hashes = 100
    lsh = MinHashLSH(documents, num_hashes)

    print(f"Loaded {len(documents)} documents. Starting LSH pipeline...")
    
    # Perform LSH
    buckets = lsh.perform_lsh()

    # Test the quality of LSH buckets
    lsh.jaccard_similarity_test(buckets, documents)


    
if __name__ == '__main__':
    main()







'''
# release/logic/LSH.py
import hashlib
import itertools
from collections import defaultdict


class MinHashLSH:
    """
    Standard MinHash + LSH implementation for near-duplicate detection.
    """

    def __init__(self, documents, num_hashes=100, shingle_size=2, jaccard_threshold=0.8):
        self.documents = documents
        self.num_hashes = num_hashes
        self.k = shingle_size
        self.jaccard_threshold = jaccard_threshold

        self.prime = 4294967311  # large prime
        self.hash_coeffs = self._generate_hash_coeffs()

        self.shingle_sets = [self._shingle(doc) for doc in documents]

    # ------------------------------------------------------------------
    # Shingling
    # ------------------------------------------------------------------
    def _shingle(self, document):
        words = str(document).lower().split()
        shingles = set()
        for i in range(len(words) - self.k + 1):
            shingles.add(" ".join(words[i:i + self.k]))
        return shingles

    # ------------------------------------------------------------------
    # Hash functions for MinHash
    # ------------------------------------------------------------------
    def _generate_hash_coeffs(self):
        """
        Generate deterministic hash functions of form:
        h(x) = (a*x + b) % prime
        """
        coeffs = []
        for i in range(self.num_hashes):
            a = 1 + i * 2
            b = 3 + i * 5
            coeffs.append((a, b))
        return coeffs

    def _hash_shingle(self, shingle):
        """
        Deterministic hash for shingles using md5.
        """
        return int(hashlib.md5(shingle.encode("utf-8")).hexdigest(), 16)

    # ------------------------------------------------------------------
    # MinHash
    # ------------------------------------------------------------------
    def build_minhash_signatures(self):
        """
        Build MinHash signatures without characteristic matrix.
        """
        signatures = []

        for shingles in self.shingle_sets:
            signature = [float("inf")] * self.num_hashes

            for shingle in shingles:
                shingle_hash = self._hash_shingle(shingle)

                for i, (a, b) in enumerate(self.hash_coeffs):
                    hash_val = (a * shingle_hash + b) % self.prime
                    if hash_val < signature[i]:
                        signature[i] = hash_val

            signatures.append(signature)

        return signatures

    # ------------------------------------------------------------------
    # LSH (Banding)
    # ------------------------------------------------------------------
    def lsh_buckets(self, signatures, bands):
        """
        Split MinHash signatures into bands and bucket documents.
        """
        assert self.num_hashes % bands == 0, "num_hashes must be divisible by bands"

        rows_per_band = self.num_hashes // bands
        buckets = defaultdict(list)

        for doc_id, sig in enumerate(signatures):
            for band in range(bands):
                start = band * rows_per_band
                end = start + rows_per_band

                band_sig = tuple(sig[start:end])
                bucket_key = (band, band_sig)  # deterministic

                buckets[bucket_key].append(doc_id)

        return buckets

    # ------------------------------------------------------------------
    # Jaccard Similarity
    # ------------------------------------------------------------------
    def jaccard(self, set1, set2):
        if not set1 and not set2:
            return 0.0
        return len(set1 & set2) / len(set1 | set2)

    # ------------------------------------------------------------------
    # Near Duplicate Detection
    # ------------------------------------------------------------------
    def find_near_duplicates(self, bands=25):
        """
        Main pipeline: MinHash → LSH → Jaccard filtering.
        Returns list of near-duplicate document pairs.
        """
        signatures = self.build_minhash_signatures()
        buckets = self.lsh_buckets(signatures, bands)

        candidate_pairs = set()

        for docs in buckets.values():
            if len(docs) > 1:
                for pair in itertools.combinations(docs, 2):
                    candidate_pairs.add(tuple(sorted(pair)))

        near_duplicates = []

        for d1, d2 in candidate_pairs:
            score = self.jaccard(self.shingle_sets[d1], self.shingle_sets[d2])
            if score >= self.jaccard_threshold:
                near_duplicates.append((d1, d2, score))

        return near_duplicates


# ----------------------------------------------------------------------
# Testing with Fake Data
# ----------------------------------------------------------------------
def main():
    import json

    try:
        with open("LSHFakeData.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("LSHFakeData.json not found.")
        return

    documents = [doc["descriptions"][0] for doc in data]

    lsh = MinHashLSH(
        documents,
        num_hashes=100,
        shingle_size=2,
        jaccard_threshold=0.8
    )

    duplicates = lsh.find_near_duplicates(bands=25)

    print(f"Detected {len(duplicates)} near-duplicate pairs:\n")
    for d1, d2, score in duplicates:
        print(f"Doc {d1} <-> Doc {d2} | Jaccard = {score:.3f}")


if __name__ == "__main__":
    main()
'''