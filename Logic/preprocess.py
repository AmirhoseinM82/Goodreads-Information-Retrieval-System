#release/logic/preprocess.py
import re
import string
import json
import csv

from nltk.stem import PorterStemmer


class Preprocessor:
    def __init__(self, custom_stopwords_path='./Logic/stopwords.txt'):
        """
        Initialize the preprocessor, compile patterns, load components, etc.
        """
        pattern = r'\S*http\S*|\S*www\S*|\S+\.ir\S*|\S+\.com\S*|\S+\.org\S*|\S*@\S*'
        self.link_pattern = re.compile(pattern)
        
        # بارگذاری Stopwords از فایل
        self.stopwords = set()
        try:
            with open(custom_stopwords_path, 'r', encoding='utf-8') as f:
                self.stopwords = set(line.strip().lower() for line in f if line.strip())
        except FileNotFoundError:
            print(f"Warning: Stopwords file not found at {custom_stopwords_path}. Using empty stopwords list.")
            
        # مقداردهی Stemmer
        self.stemmer = PorterStemmer()



    def preprocess_text(self, text: str) -> str:
        """
        Apply preprocessing pipeline to a single text document.
        """
        if not isinstance(text, str):
            return ""
            
        # 1. Link & Email Removal
        text = self.link_pattern.sub(' ', text)
        
        # 2. Case-folding (Lowercasing)
        text = text.lower()
        
        # 3. Punctuation Removal
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # 4. Tokenization & Stopwords removal
        tokens = self.remove_stopwords(text)
        
        # 5. Normalization (Stemming)
        normalized_tokens = [self.normalize(word) for word in tokens]
        
        return ' '.join(normalized_tokens)

    def remove_stopwords(self, text: str) -> list:
        """
        Remove stopwords from the text.
        """
        tokens = text.split()
        return [word for word in tokens if word not in self.stopwords]        
    
    def normalize(self, word: str) -> str:
        """
        Normalize the text by stemming, lemmatization, etc.

        Parameters
        ----------
        word : str
            The word to be normalized.

        Returns
        ----------
        list
            The normalized word.
        """

        return self.stemmer.stem(word)

    def preprocess_many(self, documents: list) -> list:
        """
        Apply preprocessing pipeline to a list of documents.
        """
        return [self.preprocess_text(doc) for doc in documents]
    


def preprocess_docs(docs: list):
    """
    Apply preprocessing to specific fields in a list of documents in-place.
    
    Args:
        docs (list): List of document dictionaries to preprocess
        
    Returns:
        None: Modifies the input list in-place
    
    Notes:
        Preprocesses the following fields: title, description, author
        Handles both string and list field types
    """
    preprocessor = Preprocessor()
    fields_to_process = ['title', 'description', 'author', 'genres', 'characters']
    
    for doc in docs:
        for field in fields_to_process:
            if field in doc and doc[field]:
                if isinstance(doc[field], str):
                    doc[field] = preprocessor.preprocess_text(doc[field])
                elif isinstance(doc[field], list):
                    # پردازش تک‌تک عناصر اگر فیلد به صورت لیست باشد
                    doc[field] = [preprocessor.preprocess_text(item) if isinstance(item, str) else item for item in doc[field]]



def csv_to_json(csv_file_path, json_file_path):
    """
    Convert a CSV file to JSON format with specific field mapping.
    
    Args:
        csv_file_path (str): Path to the input CSV file
        json_file_path (str): Path where the output JSON file will be saved
        
    Returns:
        None: Writes output directly to JSON file
    
    Notes:
        Maps CSV fields to JSON structure including:
        - id (from bookId)
        - title, author, description
        - genres, characters, languages (split by commas)
        - publish_date, num_pages, avg_rating
    """
    data = []
    
    with open(csv_file_path, mode='r', encoding='utf-8-sig') as csv_file:
        reader = csv.DictReader(csv_file)
        
        for row in reader:
            doc = {
                "id": row.get("bookId", ""),
                "title": row.get("title", ""),
                "author": row.get("author", ""),
                "description": row.get("description", ""),
                # تبدیل رشته‌های جدا شده با کاما به لیست
                "genres": [g.strip() for g in row.get("genres", "").split(",") if g.strip()],
                "characters": [c.strip() for c in row.get("characters", "").split(",") if c.strip()],
                "languages": [l.strip() for l in row.get("language", row.get("languages", "")).split(",") if l.strip()],
                "publish_date": row.get("publishDate", row.get("publish_date", "")),
                "num_pages": row.get("pages", row.get("num_pages", "")),
                "avg_rating": row.get("rating", row.get("avg_rating", ""))
            }
            data.append(doc)
            
    with open(json_file_path, mode='w', encoding='utf-8') as json_file:
        json.dump(data, json_file, indent=4, ensure_ascii=False)
    
    print(f"Successfully converted {csv_file_path} to {json_file_path}")


if __name__ == '__main__':


    csv_to_json('top_3000_rated_books.csv','crawled.json')

    
    json_file_path = 'crawled.json'
    with open(json_file_path, "r", encoding='utf-8') as file:
        docs = json.load(file)

    preprocess_docs(docs)

    with open('preprocessed.json', "w", encoding='utf-8') as file:
        file.write(json.dumps(docs))
