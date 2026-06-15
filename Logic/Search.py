#release/logic/search.py
from Logic.preprocess import Preprocessor
from Logic.Scorer import Scorer
from Logic.indexer import Indexes, Index_types, Index_reader


class SearchEngine:
    def __init__(self, path="index/"):
        """
        Initializes the search engine based on your indexing structure.
        """
        self.path = path
        self.fields = [Indexes.CHARACTERS, Indexes.GENRES, Indexes.DESCRIPTIONS]

        self.document_indexes = {
            Indexes.CHARACTERS: Index_reader(path, Indexes.CHARACTERS).index,
            Indexes.GENRES: Index_reader(path, Indexes.GENRES).index,
            Indexes.DESCRIPTIONS: Index_reader(path, Indexes.DESCRIPTIONS).index,
        }

        self.tiered_index = {}
        for field in self.fields:
            try:
                self.tiered_index[field] = Index_reader(path, field, Index_types.TIERED).index
            except Exception:
                self.tiered_index[field] = {
                    "first_tier": self.document_indexes[field],
                    "second_tier": {},
                    "third_tier": {},
                }

        self.document_lengths_index = {
            Indexes.CHARACTERS: Index_reader(path, Indexes.CHARACTERS, Index_types.DOCUMENT_LENGTH).index,
            Indexes.GENRES: Index_reader(path, Indexes.GENRES, Index_types.DOCUMENT_LENGTH).index,
            Indexes.DESCRIPTIONS: Index_reader(path, Indexes.DESCRIPTIONS, Index_types.DOCUMENT_LENGTH).index,
        }

        self.documents_index = Index_reader(path, Indexes.DOCUMENTS).index

        try:
            self.metadata_index = Index_reader(path, Indexes.DOCUMENTS, Index_types.METADATA).index
        except Exception:
            self.metadata_index = {
                "document_count": len(self.documents_index),
                "average_document_length": {
                    field.value: (
                        sum(self.document_lengths_index[field].values()) / len(self.document_lengths_index[field])
                        if len(self.document_lengths_index[field]) > 0 else 0.0
                    )
                    for field in self.fields
                },
            }

    def search(
        self,
        query,
        method,
        weights,
        safe_ranking=True,
        max_results=10,
        smoothing_method=None,
        alpha=0.5,
        lamda=0.5,
    ):
        """
        Search for documents relevant to the query.

        Input:
            query (str | list): Input query as raw text or token list.
            method (str): Retrieval method.
            weights (dict): Weight of each field in final ranking.
            safe_ranking (bool): Whether to use full-index ranking.
            max_results (int | None): Maximum number of returned results.
            smoothing_method (str | None): Smoothing method for unigram model.
            alpha (float): Bayesian smoothing parameter.
            lamda (float): Mixture smoothing parameter.

        Output:
            list: Ranked list of (document_id, score) tuples.

        Function:
            Preprocesses the query, computes scores for each field using the
            selected retrieval approach, aggregates the field scores, and returns
            the ranked result list.
        """
        self.preprocessor = Preprocessor()
        self.doc_count = len(self.documents_index)
        # 1. Preprocess Query
        if isinstance(query, str):
            tokenized_query = self.preprocessor.preprocess_text(query).split()
        else:
            tokenized_query = query
            
        scores = {field: {} for field in self.fields}
        final_scores = {}

        # 2. Compute Scores
        if smoothing_method:
            self.find_scores_with_unigram_model(tokenized_query, smoothing_method, weights, scores, alpha, lamda)
        elif safe_ranking:
            self.find_scores_with_safe_ranking(tokenized_query, method, weights, scores)
        else:
            self.find_scores_with_unsafe_ranking(tokenized_query, method, weights, max_results, scores)

        # 3. Aggregate
        self.aggregate_scores(weights, scores, final_scores)

        # 4. Sort and return top-K
        sorted_docs = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        if max_results and max_results > 0:
            sorted_docs = sorted_docs[:max_results]
            
        return sorted_docs


    def aggregate_scores(self, weights, scores, final_scores):
        """
        Aggregates the scores of different fields.
        """
        for field, weight in weights.items():
            if weight == 0 or field not in scores:
                continue
            for doc_id, score in scores[field].items():
                final_scores[doc_id] = final_scores.get(doc_id, 0.0) + weight * score

    def find_scores_with_unsafe_ranking(self, query, method, weights, max_results, scores):
        """
        Compute scores using tiered indexes.

        Input:
            query (list): Tokenized query.
            method (str): Retrieval method.
            weights (dict): Field weights.
            max_results (int | None): Maximum number of results to consider.
            scores (dict): Output dictionary for scores.

        Output:
            None

        Function:
            Computes document scores using the tiered index structure.
        """
        for field in self.fields:
            if weights.get(field, 0) == 0:
                continue
            
            # Using Tiered Indexes: Search tier by tier until we have enough results
            field_scores = {}
            for tier in ["first_tier", "second_tier", "third_tier"]:
                tier_index = self.tiered_index[field].get(tier, {})
                scorer = Scorer(tier_index, self.doc_count)
                
                if method.lower() == "okapibm25":
                    avg_len = self._get_average_length(field)
                    tier_res = scorer.compute_socres_with_okapi_bm25(query, avg_len, self.document_lengths_index[field])
                else:
                    tier_res = scorer.compute_scores_with_vector_space_model(query, method)
                
                field_scores = self.merge_scores(field_scores, tier_res)
                if max_results and len(field_scores) >= max_results:
                    break
            
            scores[field] = field_scores



    def find_scores_with_safe_ranking(self, query, method, weights, scores):
        """
        Compute scores using the full indexes.

        Input:
            query (list): Tokenized query.
            method (str): Retrieval method.
            weights (dict): Field weights.
            scores (dict): Output dictionary for scores.

        Output:
            None

        Function:
            Computes document scores using the complete index of each field.
        """
        for field in self.fields:
            if weights.get(field, 0) == 0:
                continue
                
            scorer = Scorer(self.document_indexes[field], self.doc_count)
            
            if method.lower() == "okapibm25":
                avg_len = self._get_average_length(field)
                scores[field] = scorer.compute_socres_with_okapi_bm25(
                    query, avg_len, self.document_lengths_index[field]
                )
            else:
                scores[field] = scorer.compute_scores_with_vector_space_model(query, method)


    def find_scores_with_unigram_model(
        self, query, smoothing_method, weights, scores, alpha=0.5, lamda=0.5
    ):
        """
        Compute scores using the unigram language model.

        Input:
            query (list): Tokenized query.
            smoothing_method (str): Selected smoothing method.
            weights (dict): Field weights.
            scores (dict): Output dictionary for scores.
            alpha (float): Bayesian smoothing parameter.
            lamda (float): Mixture smoothing parameter.

        Output:
            None

        Function:
            Computes document scores for each field using a unigram language model.
        """
        for field in self.fields:
            if weights.get(field, 0) == 0:
                continue
                
            scorer = Scorer(self.document_indexes[field], self.doc_count)
            scores[field] = scorer.compute_scores_with_unigram_model(
                query, smoothing_method, self.document_lengths_index[field], alpha, lamda
            )

    def merge_scores(self, scores1, scores2):
        """
        Merges two dictionaries of scores.
        """
        merged = dict(scores1)
        for doc_id, score in scores2.items():
            merged[doc_id] = merged.get(doc_id, 0.0) + score
        return merged

    def _get_average_length(self, field):
        avg_lengths = self.metadata_index.get("average_document_length", {})
        if field.value in avg_lengths:
            return avg_lengths[field.value]
        if field in avg_lengths:
            return avg_lengths[field]
        lengths = self.document_lengths_index[field]
        return sum(lengths.values()) / len(lengths) if len(lengths) > 0 else 0.0


if __name__ == "__main__":
    search_engine = SearchEngine()
    query = "magic adventure"
    method = "lnc.ltc"
    weights = {
        Indexes.CHARACTERS: 1,
        Indexes.GENRES: 1,
        Indexes.DESCRIPTIONS: 1,
    }
    result = search_engine.search(query, method, weights)
    print(result)