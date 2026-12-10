# Third-party resources and licensing

The repository does not redistribute the base-model weights, public training datasets, spaCy packages, CAMeL model data or hosted-model weights. The pinned model and source dataset revisions can be retrieved independently. The trained PEFT adapter is published separately with its model card.

- Qwen3-1.7B: Apache License 2.0; [base model card](https://huggingface.co/Qwen/Qwen3-1.7B).
- Gretel synthetic PII finance multilingual: Apache License 2.0; [dataset card](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual).
- Sitr Arabic PII: Apache License 2.0; [dataset card](https://huggingface.co/datasets/mabahboh/sitr-arabic-pii).
- Presidio analyzer: MIT; [project](https://github.com/microsoft/presidio).
- spaCy and the separately installed English model: see [spaCy models](https://spacy.io/models/en).
- CAMeL Tools and the AraBERT NER package: consult the software license and the [individual package license](https://camel-tools.readthedocs.io/en/latest/reference/packages.html) before redistributing data or weights.
- GroqCloud is a separate remote inference service subject to its provider terms and quota. No hosted model weights are redistributed or trained by this project.

The fictional project dataset and review records must not be mistaken for real customer information. Public benchmark evidence is anonymized; identifying human review records remain private.
