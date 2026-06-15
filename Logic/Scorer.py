#release/logic/scorer.py
import math
from collections import Counter


class Scorer:
    def __init__(self, index, number_of_documents):
        """
        Initializes the Scorer.

        Parameters
        ----------
        index : dict
            The inverted index with structure {term: {document_id: tf}}.
        number_of_documents : int
            The number of documents in the collection.
        """
        self.index = index
        self.idf = {}
        self.N = max(int(number_of_documents), 1)
        self._collection_frequencies = None
        self._collection_length = None

    def get_list_of_documents(self, query):
        """
        Returns a list of documents that contain at least one of the terms in the query.
        """
        docs = set()
        for term in query:
            if term in self.index:
                docs.update(self.index[term].keys())
        return list(docs)

    def get_idf(self, term):
        """
        Returns the inverse document frequency of a term.
        """
        if term in self.idf:
            return self.idf[term]
        df = len(self.index.get(term, {}))
        if df == 0:
            return 0.0
        # استفاده از لگاریتم در مبنای 10 برای idf: $\log_{10}(N / df)$
        val = math.log10(self.N / df)
        self.idf[term] = val
        return val

    def get_query_tfs(self, query):
        """
        Returns the term frequencies of the terms in the query.
        """
        return dict(Counter(query))

    def compute_scores_with_vector_space_model(self, query, method):
        """
        Compute scores with vector space model.
        """
        doc_method, query_method = method.split('.')
        query_tfs = self.get_query_tfs(query)
        documents = self.get_list_of_documents(query)
        scores = {}
        for doc_id in documents:
            score = self.get_vector_space_model_score(query, query_tfs, doc_id, doc_method, query_method)
            if score > 0:
                scores[doc_id] = score
        return scores


    def get_vector_space_model_score(
        self, query, query_tfs, document_id, document_method, query_method
    ):
        """
        Returns the Vector Space Model score of a document for a query.
        """
        doc_tf_mode, doc_df_mode, doc_norm_mode = document_method[0], document_method[1], document_method[2]
        q_tf_mode, q_df_mode, q_norm_mode = query_method[0], query_method[1], query_method[2]

        doc_weights = []
        query_weights = []

        unique_query_terms = list(query_tfs.keys())

        for term in unique_query_terms:
            # Document weight
            tf_doc = self.index.get(term, {}).get(document_id, 0)
            w_doc = self._apply_tf(tf_doc, doc_tf_mode)
            if doc_df_mode == 't':
                w_doc *= self.get_idf(term)
            doc_weights.append(w_doc)

            # Query weight
            tf_q = query_tfs[term]
            w_q = self._apply_tf(tf_q, q_tf_mode)
            if q_df_mode == 't':
                w_q *= self.get_idf(term)
            query_weights.append(w_q)

        if doc_norm_mode == 'c':
            doc_weights = self._cosine_normalize(doc_weights)
        if q_norm_mode == 'c':
            query_weights = self._cosine_normalize(query_weights)

        score = sum(d * q for d, q in zip(doc_weights, query_weights))
        return score


    def compute_socres_with_okapi_bm25(
        self, query, average_document_field_length, document_lengths
    ):
        """
        Compute scores with Okapi BM25.
        """
        documents = self.get_list_of_documents(query)
        scores = {}
        for doc_id in documents:
            score = self.get_okapi_bm25_score(query, doc_id, average_document_field_length, document_lengths)
            if score > 0:
                scores[doc_id] = score
        return scores

    def get_okapi_bm25_score(
        self, query, document_id, average_document_field_length, document_lengths
    ):
        """
        Returns the Okapi BM25 score of a document for a query.
        """
        k1 = 1.2
        b = 0.75
        score = 0.0
        doc_len = document_lengths.get(document_id, average_document_field_length)
        
        for term in set(query):
            tf = self.index.get(term, {}).get(document_id, 0)
            if tf == 0:
                continue
            df = len(self.index.get(term, {}))
            
            # IDF in BM25: $\ln((N - df + 0.5) / (df + 0.5) + 1)$
            idf = math.log(((self.N - df + 0.5) / (df + 0.5)) + 1.0)
            
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (doc_len / average_document_field_length))
            score += idf * (numerator / denominator)
            
        return score

    def compute_scores_with_unigram_model(
        self, query, smoothing_method, document_lengths=None, alpha=0.5, lamda=0.5
    ):
        """
        Calculates scores for each document based on the unigram model.
        """
        documents = self.get_list_of_documents(query)
        scores = {}
        for doc_id in documents:
            score = self.compute_score_with_unigram_model(
                query, doc_id, smoothing_method, document_lengths, alpha, lamda
            )
            if score != float('-inf'):
                # Exponentiate to return to regular probability space if preferred, 
                # but standard practice is to rank by log-score.
                scores[doc_id] = score
        return scores

    def compute_score_with_unigram_model(
        self, query, document_id, smoothing_method, document_lengths, alpha, lamda
    ):
        """
        Calculates the unigram score of a document for a query.
        """
        self._prepare_collection_stats()
        doc_len = document_lengths.get(document_id, 1)
        score = 0.0 # Using log probabilities to prevent underflow

        for term in query:
            tf = self.index.get(term, {}).get(document_id, 0)
            cf = self._collection_frequencies.get(term, 0)
            p_term_collection = cf / self._collection_length

            if smoothing_method == 'naive':
                p_term_doc = tf / doc_len if doc_len > 0 else 0
                if p_term_doc == 0:
                    return float('-inf')
                score += math.log(p_term_doc)
                
            elif smoothing_method == 'bayes':
                # Dirichlet Smoothing
                p_term_doc = (tf + alpha * p_term_collection) / (doc_len + alpha)
                if p_term_doc == 0:
                    return float('-inf')
                score += math.log(p_term_doc)
                
            elif smoothing_method == 'mixture':
                # Jelinek-Mercer Smoothing
                p_term_doc = (tf / doc_len) if doc_len > 0 else 0
                smoothed_p = (lamda * p_term_doc) + ((1 - lamda) * p_term_collection)
                if smoothed_p == 0:
                    return float('-inf')
                score += math.log(smoothed_p)
                
        return score

    def _apply_tf(self, tf, mode):
        """
        Apply term frequency (tf) weighting based on the specified mode.
        mode (str): Weighting scheme:
            - 'n'
            - 'l'

        """
        if tf == 0:
            return 0.0
        if mode == 'n':
            return tf
        elif mode == 'l':
            return 1.0 + math.log10(tf)
        return tf

    def _cosine_normalize(self, weights):
        """
        Normalize a vector of term weights using cosine normalization.
        """
        norm = math.sqrt(sum(w * w for w in weights))
        if norm == 0:
            return weights
        return [w / norm for w in weights]

    def _prepare_collection_stats(self):
        """
        Compute and cache collection-wide statistics for the index.
        """
        if self._collection_frequencies is None:
            self._collection_frequencies = {}
            total_len = 0
            for term, doc_dict in self.index.items():
                cf = sum(doc_dict.values())
                self._collection_frequencies[term] = cf
                total_len += cf
            self._collection_length = max(total_len, 1)
