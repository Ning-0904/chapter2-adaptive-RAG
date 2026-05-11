import re
import string
from typing import List, Tuple


class Evaluate:
    def normalize_answer(self, s):
        """Lower text and remove punctuation, articles and extra whitespace."""

        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)

        def white_space_fix(text):
            return ' '.join(text.split())

        def remove_punc(text):
            return ''.join(ch for ch in text if ch not in set(string.punctuation))

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def normalize_answer_for_Musique(self, s):
        """Lower text and remove punctuation, articles and extra whitespace.
        Modified from SQuAD official script to treat hyphens as word separators.
        """

        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)

        def white_space_fix(text):
            return ' '.join(text.split())

        def remove_punc(text):
            # Treat hyphens as spaces before removing punctuation
            text = re.sub(r'[-–—]', ' ', text)
            exclude = set(string.punctuation)
            return ''.join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def evaluate_2wiki(self, dataset: List[Tuple[str, str, str, str, float, float]]):
        """
        Args:
            dataset: 由(query_id, question, answer, predict)构成的列表
        """
        results = []
        total_em, total_f1, total_precision, total_recall = 0, 0, 0, 0
        for query_id, query, answer, predict, precision, recall in dataset:
            em = self.exact_match_score(predict, answer)
            f1 = self.f1_score(predict, answer)
            results.append((query_id, query, answer, predict, em, f1, precision, recall))
            total_em += em
            total_f1 += f1
            total_precision += precision
            total_recall += recall

        avg_em = total_em / len(dataset) if dataset else 0
        avg_f1 = total_f1 / len(dataset) if dataset else 0
        avg_precision = total_precision / len(dataset) if dataset else 0
        avg_recall = total_recall / len(dataset) if dataset else 0
        # return results, avg_em, avg_f1
        return results, avg_em, avg_f1, avg_precision, avg_recall

    def f1_score(self, prediction, ground_truth):
        """计算单个预测的F1"""
        prediction_tokens = self.normalize_answer(prediction).split()
        ground_truth_tokens = self.normalize_answer(ground_truth).split()
        common = set(prediction_tokens) & set(ground_truth_tokens)
        num_same = sum(min(prediction_tokens.count(w), ground_truth_tokens.count(w)) for w in common)
        if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
            return int(prediction_tokens == ground_truth_tokens)
        if num_same == 0:
            return 0
        precision = num_same / len(prediction_tokens)
        recall = num_same / len(ground_truth_tokens)
        return 2 * precision * recall / (precision + recall)

    def exact_match_score(self, prediction, ground_truth):
        return int(self.normalize_answer(prediction) == self.normalize_answer(ground_truth))

    def evaluate_musique(self, dataset: List[Tuple[str, str, str, str, float, float, List]]):
        """
        Args:
            dataset: 由(query_id, question, answer, predict)构成的列表
        """
        results = []
        total_em, total_f1, total_precision, total_recall = 0, 0, 0, 0
        for query_id, query, answer, predict, precision, recall, candidates in dataset:
            # all_answers = [answer]
            # if candidates:
            #     all_answers.extend(candidates)

            # 计算 max EM / F1
            # em_scores = [self.exact_match_score(predict, a) for a in all_answers]
            # f1_scores = [self.f1_score(predict, a) for a in all_answers]
            #
            # em = max(em_scores)
            # f1 = max(f1_scores)
            em = self.exact_match_score(predict, answer)
            f1 = self.f1_score(predict, answer)
            results.append((query_id, query, answer, predict, em, f1, precision, recall))
            total_em += em
            total_f1 += f1
            total_precision += precision
            total_recall += recall


        avg_em = total_em / len(dataset) if dataset else 0
        avg_f1 = total_f1 / len(dataset) if dataset else 0
        avg_precision = total_precision / len(dataset) if dataset else 0
        avg_recall = total_recall / len(dataset) if dataset else 0
        # return results, avg_em, avg_f1
        return results, avg_em, avg_f1, avg_precision, avg_recall
