from typing import Dict
import torch
from sklearn.metrics import classification_report, confusion_matrix


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
	preds = torch.argmax(logits, dim=1)
	correct = (preds == targets).sum().item()
	return correct / targets.size(0)


def classification_report_from_outputs(all_preds, all_targets, class_names) -> Dict:
	return classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)


def confusion_matrix_from_outputs(all_preds, all_targets):
	return confusion_matrix(all_targets, all_preds)
