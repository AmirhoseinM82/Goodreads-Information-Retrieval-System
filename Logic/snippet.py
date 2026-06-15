#release/logic/snippet.py
import string
from collections import deque
from typing import Callable, List, Tuple, Dict

class Snippet:
    """
    A class to generate relevant text snippets from documents based on a search query.
    
    It uses a single-pass sliding window with a 'lag' mechanism to ensure keywords
    at the very beginning and very end of documents are treated as potential centers.
    """

    def __init__(self, normalize_function: Callable, remove_stopword_function: Callable, number_of_words_on_each_side: int = 5):
        """
        Initialize the Snippet generator.

        Args:
            normalize_function (Callable): A function that takes a word and returns its stemmed/normalized version.
            remove_stopword_function (Callable): A function that takes a query string and returns a list of filtered tokens.
            number_of_words_on_each_side (int): Number of words to include to the left and right of a keyword.
        """
        self.number_of_words_on_each_side = number_of_words_on_each_side
        self.normalize = normalize_function
        self.remove_stopword = remove_stopword_function
        self.win_size = (2 * number_of_words_on_each_side) + 1

    def find_snippet(self, raw_doc: str, query: str) -> Tuple[str, List[str]]:
        """
        Main orchestrator for snippet generation.

        Parameters:
            raw_doc (str): The original document string.
            query (str): The user's search query string.

        Returns:
            final_snippet (str): The formatted snippet with '***' highlighting and '...' separators.
            not_exist_words (list): The list of words from the query that were not found in the document.
        """
        # 1. Extract query set
        query_tokens = self.remove_stopword(query)
        query_set = {self.normalize(q) for q in query_tokens if q.strip()}

        # 2. Tokenize raw doc and create normalized cache
        doc_tokens = raw_doc.split()
        normalized_cache = [self.normalize(token) for token in doc_tokens]

        # 3. Identify best windows
        best_windows, not_exist_words = self._identify_best_windows(doc_tokens, normalized_cache, query_set)

        # 4. Merge overlapping windows
        merged_windows = self._merge_windows(best_windows)

        # 5. Create final text
        final_snippet = self._create_snippet_text(doc_tokens, normalized_cache, merged_windows, query_set)

        return final_snippet, not_exist_words


    def _identify_best_windows(self, doc_tokens: list, normalized_cache: list, query_set: set) -> List[Tuple[int, int]]:
        """
        Uses a sliding window to score the 'density' of query matches.
        
        Parameters:
            doc_tokens (list): List of original words from the document.
            normalized_cache (list): List of the same words, but normalized/stemmed.
            query_set (set): Set of normalized query stems.

        Returns:
            list: A list of (start_index, end_index) for the best windows found.
        """
        best_windows = []
        not_exist_words = []
        doc_length = len(normalized_cache)

        for q_term in query_set:
            occurrences = [i for i, token in enumerate(normalized_cache) if token == q_term]
            
            if not occurrences:
                not_exist_words.append(q_term)
                continue

            best_window = None
            max_density = -1

            # Find the optimal window for this query term based on highest concentration of ALL query terms
            for idx in occurrences:
                start = max(0, idx - self.number_of_words_on_each_side)
                end = min(doc_length - 1, idx + self.number_of_words_on_each_side)
                
                # Calculate density: number of query terms in this window
                window_tokens = normalized_cache[start:end + 1]
                density = sum(1 for w in window_tokens if w in query_set)
                
                if density > max_density:
                    max_density = density
                    best_window = (start, end)
            
            if best_window:
                best_windows.append(best_window)

        return best_windows, not_exist_words

    def _merge_windows(self, windows: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Combines window ranges that overlap or touch.
        
        Parameters:
            windows (list): List of (start, end) index tuples.

        Returns:
            list: List of merged (start, end) index tuples.
        """
        if not windows:
            return []
            
        # Sort intervals based on starting index
        sorted_windows = sorted(windows, key=lambda x: x[0])
        merged = [sorted_windows[0]]

        for current_start, current_end in sorted_windows[1:]:
            last_start, last_end = merged[-1]
            # If overlapping or adjacent
            if current_start <= last_end + 1:
                merged[-1] = (last_start, max(last_end, current_end))
            else:
                merged.append((current_start, current_end))
                
        return merged

    def _create_snippet_text(self, doc_tokens: list, normalized_cache: list, 
                             merged_windows: List[Tuple[int, int]], query_set: set) -> str:
        """
        Constructs the final formatted snippet string.
        
        Parameters:
            doc_tokens (list): Original document tokens.
            normalized_cache (list): Stemmed document tokens.
            merged_windows (list): Merged (start, end) indices.
            query_set (set): Normalized query stems.

        Returns:
            str: The final snippet with highlights and ellipses. 
                example: "The ***wizard*** went to ***Hogwarts.*** The ***wizard*** loved magic."

        """
        if not merged_windows:
            return ""

        snippet_parts = []
        for start, end in merged_windows:
            segment = []
            for i in range(start, end + 1):
                raw_word = doc_tokens[i]
                norm_word = normalized_cache[i]
                
                if norm_word in query_set:
                    segment.append(f"***{raw_word}***")
                else:
                    segment.append(raw_word)
            snippet_parts.append(" ".join(segment))
            
        return " ... ".join(snippet_parts)