#release/logic/evaluation.py
import math
from typing import List


class Evaluation:
    def __init__(self, name: str):
        self.name = name

    def _validate(self, actual: List[List[str]], predicted: List[List[str]]):
        if len(actual) != len(predicted):
            raise ValueError("actual and predicted must have the same length")

    def calculate_precision(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates macro precision.
        """
        self._validate(actual, predicted)
        precisions = []
        for act, pred in zip(actual, predicted):
            if not pred:
                precisions.append(0.0)
                continue
            relevant_retrieved = len(set(act).intersection(set(pred)))
            precisions.append(relevant_retrieved / len(pred))
        return sum(precisions) / len(precisions) if precisions else 0.0

    def calculate_recall(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates macro recall.
        """
        self._validate(actual, predicted)
        recalls = []
        for act, pred in zip(actual, predicted):
            if not act:
                recalls.append(0.0)
                continue
            relevant_retrieved = len(set(act).intersection(set(pred)))
            recalls.append(relevant_retrieved / len(act))
        return sum(recalls) / len(recalls) if recalls else 0.0

    def calculate_F1(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates F1 score.
        """
        precision = self.calculate_precision(actual, predicted)
        recall = self.calculate_recall(actual, predicted)
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    def _average_precision_single(self, actual: List[str], predicted: List[str]) -> float:
        if not actual:
            return 0.0
        relevant_docs = set(actual)
        hit_count = 0
        sum_precisions = 0.0
        
        for i, doc in enumerate(predicted):
            if doc in relevant_docs:
                hit_count += 1
                sum_precisions += hit_count / (i + 1.0)
                
        return sum_precisions / len(relevant_docs)

    def calculate_AP(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates mean AP across all queries.
        """
        self._validate(actual, predicted)
        aps = [self._average_precision_single(act, pred) for act, pred in zip(actual, predicted)]
        return sum(aps) / len(aps) if aps else 0.0

    def calculate_MAP(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates MAP.
        """
        return self.calculate_AP(actual, predicted)

    def _dcg_single(self, actual: List[str], predicted: List[str]) -> float:
        dcg = 0.0
        relevant_docs = set(actual)
        for i, doc in enumerate(predicted):
            if doc in relevant_docs:
                # Binary relevance: rel_i = 1
                dcg += 1.0 / math.log2(i + 2) # i is 0-indexed, so i+2 corresponds to rank+1
        return dcg

    def cacluate_DCG(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates mean DCG.
        """
        self._validate(actual, predicted)
        dcgs = [self._dcg_single(act, pred) for act, pred in zip(actual, predicted)]
        return sum(dcgs) / len(dcgs) if dcgs else 0.0

    def cacluate_NDCG(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates mean NDCG.
        """
        self._validate(actual, predicted)
        ndcgs = []
        for act, pred in zip(actual, predicted):
            dcg = self._dcg_single(act, pred)
            # IDCG is DCG of ideal ranking (all relevant docs at the top)
            idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(act), len(pred))))
            if idcg == 0:
                ndcgs.append(0.0)
            else:
                ndcgs.append(dcg / idcg)
        return sum(ndcgs) / len(ndcgs) if ndcgs else 0.0

    def cacluate_RR(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculate reciprocal rank.
        """
        return self.cacluate_MRR(actual, predicted)

    def cacluate_MRR(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates MRR.
        """
        self._validate(actual, predicted)
        rrs = []
        for act, pred in zip(actual, predicted):
            relevant_docs = set(act)
            rr = 0.0
            for i, doc in enumerate(pred):
                if doc in relevant_docs:
                    rr = 1.0 / (i + 1)
                    break
            rrs.append(rr)
        return sum(rrs) / len(rrs) if rrs else 0.0
        
    def print_evaluation(self, precision, recall, f1, ap, map, dcg, ndcg, rr, mrr):
        """
        Prints the evaluation metrics.
        """
        print(f"name = {self.name}")
        print(f"Precision = {precision:.6f}")
        print(f"Recall = {recall:.6f}")
        print(f"F1 = {f1:.6f}")
        print(f"AP = {ap:.6f}")
        print(f"MAP = {map:.6f}")
        print(f"DCG = {dcg:.6f}")
        print(f"NDCG = {ndcg:.6f}")
        print(f"RR = {rr:.6f}")
        print(f"MRR = {mrr:.6f}")

    def log_evaluation(self, precision, recall, f1, ap, map, dcg, ndcg, rr, mrr):
        """
        Use Wandb to log the evaluation metrics.
        """
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'ap': ap,
                    'map': map,
                    'dcg': dcg,
                    'ndcg': ndcg,
                    'rr': rr,
                    'mrr': mrr,
                })
        except Exception:
            pass

    def calculate_evaluation(self, actual: List[List[str]], predicted: List[List[str]]):
        """
        Call all functions to calculate evaluation metrics.
        """
        self._validate(actual, predicted)
        precision = self.calculate_precision(actual, predicted)
        recall = self.calculate_recall(actual, predicted)
        f1 = self.calculate_F1(actual, predicted)
        ap = self.calculate_AP(actual, predicted)
        map_ = self.calculate_MAP(actual, predicted)
        dcg = self.cacluate_DCG(actual, predicted)
        ndcg = self.cacluate_NDCG(actual, predicted)
        rr = self.cacluate_RR(actual, predicted)
        mrr = self.cacluate_MRR(actual, predicted)
        
        self.print_evaluation(precision, recall, f1, ap, map_, dcg, ndcg, rr, mrr)
        self.log_evaluation(precision, recall, f1, ap, map_, dcg, ndcg, rr, mrr)
        
        return {
            "precision": precision, "recall": recall, "f1": f1,
            "ap": ap, "map": map_, "dcg": dcg, "ndcg": ndcg,
            "rr": rr, "mrr": mrr
        }
