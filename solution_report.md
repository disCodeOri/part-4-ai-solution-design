# AI Solution Design Report: Medical Image Triage for Radiology

## Task 1: Business Domain

**Domain**: Healthcare

Healthcare is a great area for AI. Hospital radiology departments get thousands of images every day, but there aren't enough radiologists to read them all quickly. Using AI to sort and prioritize medical images can help patients get treated faster by spotting urgent cases early.

---

## Task 2: Business Problem Definition

### What problem is being solved?

Chest X-rays are very common in hospitals. Radiologists have to look at each one by hand to find issues like pneumonia or lung nodules. The main problem is that they look at these X-rays in the order they arrive. So, a really dangerous condition might just sit in the queue for hours while the radiologist is busy looking at normal X-rays.

The goal is to build an AI system that automatically classifies chest X-rays as **normal** or **abnormal** upon arrival, so that abnormal cases are flagged and moved to the front of the radiologist's worklist.

### Who are the users or stakeholders?

- **Radiologists**: Primary users — receive a prioritized worklist instead of a FIFO queue
- **Emergency physicians**: Benefit from faster turnaround on critical imaging
- **Patients**: Receive faster diagnoses for urgent conditions
- **Hospital administration**: Improved operational efficiency and patient throughput
- **IT/Biomedical engineering**: Responsible for system deployment and maintenance

### What is the current manual process?

1. A physician orders a chest X-ray for a patient
2. The X-ray is captured and stored in the PACS (Picture Archiving and Communication System)
3. The study enters the radiologist's reading queue in arrival order
4. The radiologist opens each study sequentially, interprets the image, and dictates a report
5. Average turnaround time ranges from 2 to 24 hours depending on volume

### Limitations of the current process

- **No prioritization**: Critical findings wait behind normal studies
- **Volume overload**: A single radiologist may need to review 80–120 studies per shift
- **Fatigue**: Diagnostic accuracy drops during long reading sessions, especially for subtle findings
- **Delays**: Life-threatening conditions (tension pneumothorax, large effusions) may not be identified for hours
- **Inconsistency**: Interpretation varies between radiologists and across shifts

---

## Task 3: AI Task Type

**Selected AI Task Type**: Image Classification

**Justification**:

This is an **image classification** problem because:

- **Input**: A single chest X-ray image (2D medical image)
- **Output**: A categorical label — either "normal" or "abnormal" (binary classification), or further subdivided into specific conditions (multi-class)
- **One label per image**: Each X-ray gets exactly one triage classification
- **No spatial localization needed**: For triage purposes, we only need to know IF an abnormality exists, not WHERE it is (that is the radiologist's job)
- **Proven approach**: CNNs have demonstrated radiologist-level performance on chest X-ray classification tasks in published research (CheXNet, 2017)

This is not object detection (no bounding boxes needed for triage), not segmentation (no pixel-level masks), and not sequence prediction (single image, not a time series).

---

## Task 4: Data Requirement Plan

### Type of data needed

- **Primary**: Chest X-ray images (posteroanterior/PA view)
- **Secondary**: Patient metadata (age, sex) and clinical history (optional for enhanced models)

### Structured or unstructured?

- **Unstructured**: Medical images (DICOM format, converted to PNG/JPEG for model input)
- **Structured**: Associated labels and metadata (CSV/database records)

### Input features

| Feature           | Type                  | Description                                 |
| ----------------- | --------------------- | ------------------------------------------- |
| Chest X-ray image | Image (2D, grayscale) | Raw pixel data, typically 2000x2000+ pixels |
| Patient age       | Numeric               | Age in years (optional demographic feature) |
| Patient sex       | Categorical           | Male/Female (optional)                      |

### Target variable / labels

- **Binary**: `normal` (0) vs `abnormal` (1) — for triage prioritization
- **Multi-label** (advanced): Specific conditions — pneumonia, cardiomegaly, effusion, nodule, pneumothorax, etc.

### Data collection method

- **Retrospective**: Extract anonymized X-rays from hospital PACS with corresponding radiology reports
- **Labels**: Derived from finalized radiology reports using NLP extraction or manual annotation by board-certified radiologists
- **Public datasets**: NIH ChestX-ray14 (~112,000 images), CheXpert (~224,000 images), MIMIC-CXR (~370,000 images) — available for research
- **Minimum viable dataset**: At least 10,000 labeled images for reasonable performance; 50,000+ recommended

### Data quality risks

| Risk                    | Impact                                                                      | Mitigation                                                                         |
| ----------------------- | --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Label noise             | Incorrect labels from NLP extraction or annotator disagreement              | Use consensus labeling (2+ radiologists), validate with expert review              |
| Class imbalance         | Most X-rays are normal (~70-80%), skewing model toward "normal" predictions | Use stratified sampling, class weights, oversampling of minority class             |
| Image quality variation | Different X-ray machines produce varying contrast, resolution, positioning  | Standardize preprocessing, include images from multiple sources                    |
| Demographic bias        | Training data may underrepresent certain populations                        | Audit dataset demographics, stratify evaluation by subgroup                        |
| Privacy/regulatory      | Medical images are protected health information (PHI)                       | De-identify all images (remove patient info from DICOM headers), comply with HIPAA |

---

## Task 5: Model Recommendation

### Recommended Model: CNN with Transfer Learning (ResNet50)

**Architecture**: ResNet50 pre-trained on ImageNet, with custom classification head for chest X-ray triage.

```
Input (224x224x3 — grayscale converted to 3-channel)
    ↓
ResNet50 Backbone (pre-trained, fine-tuned)
    ↓
Global Average Pooling
    ↓
Dense(256, ReLU) + Dropout(0.5)
    ↓
Dense(1, Sigmoid)  ← Binary: normal vs abnormal
```

**Why this model is appropriate**:

1. **Transfer learning advantage**: ResNet50 is pre-trained on over a million images (ImageNet). Even though ImageNet has regular photos instead of medical ones, the early layers still learn basic visual features like edges and shapes that work well for medical imaging. This is really helpful because medical datasets are usually much smaller.

2. **ResNet's skip connections**: The residual connections in ResNet solve the vanishing gradient problem, enabling training of very deep networks (50 layers) that can learn subtle abnormalities in X-rays.

3. **Proven in medical imaging**: ResNet-based models have achieved AUC > 0.9 on chest X-ray classification benchmarks (CheXNet used DenseNet-121, a similar architecture).

4. **Practical deployment**: ResNet50 is efficient enough for real-time inference (~50ms per image on a GPU), suitable for clinical integration.

**Alternative models considered**:

- **DenseNet-121**: Used in CheXNet; slightly better feature reuse but more memory-intensive
- **EfficientNet**: Good accuracy-efficiency tradeoff; newer architecture
- **Vision Transformer (ViT)**: State-of-the-art but requires much more training data

---

## Task 6: Evaluation Plan

### Technical Metrics

| Metric                   | Target | Why                                                                               |
| ------------------------ | ------ | --------------------------------------------------------------------------------- |
| **Recall (Sensitivity)** | > 95%  | Must catch almost all abnormal cases — missing a critical finding is unacceptable |
| **AUC-ROC**              | > 0.90 | Overall discriminative ability across all thresholds                              |
| **Specificity**          | > 80%  | Avoid excessive false alarms that erode radiologist trust                         |
| **Precision**            | > 70%  | Flagged cases should be genuinely abnormal most of the time                       |
| **F1-Score**             | > 0.80 | Balanced measure for imbalanced classes                                           |

### Business Metrics

| Metric                                    | Target             | Measurement Method                                                                    |
| ----------------------------------------- | ------------------ | ------------------------------------------------------------------------------------- |
| **Turnaround time for critical findings** | Reduce by 40%+     | Compare average time from X-ray capture to radiologist report before/after deployment |
| **Radiologist reading efficiency**        | 15–20% improvement | Studies reviewed per hour with AI-prioritized worklist vs. FIFO                       |
| **Missed critical findings**              | Reduce by 50%+     | Track cases where abnormalities were not reported within 4 hours                      |
| **Radiologist satisfaction**              | > 7/10             | Survey-based metric on worklist usefulness                                            |

### Possible Failure Cases

- **False negatives**: AI classifies an abnormal X-ray as normal → critical finding is not prioritized → delayed diagnosis. This is the most dangerous failure mode.
- **False positives**: AI flags normal X-rays as abnormal → radiologist wastes time on non-urgent cases → alert fatigue
- **Out-of-distribution images**: Pediatric X-rays, lateral views, or images with implants/devices that the model hasn't been trained on
- **Technical failures**: PACS integration errors, GPU hardware failure, network latency

### Human Review / Validation Process

- The AI system is a **triage tool, not a diagnostic tool**. It prioritizes the worklist but does not replace the radiologist's interpretation.
- Every X-ray is still reviewed by a radiologist regardless of AI classification.
- Monthly audit: Random sample of 200 AI-classified studies reviewed by a senior radiologist to monitor accuracy drift.
- Automated monitoring: Track classification distribution over time — sudden shifts may indicate data distribution changes.

---

## Task 7: Responsible AI Considerations

### Bias in Data

- Training datasets may have demographic biases — for example, if most training images come from adult male patients, the model may perform worse on female patients, children, or specific ethnic groups
- **Mitigation**: Audit model performance across demographic subgroups (age, sex, ethnicity). If performance gaps exist, collect more representative data and retrain

### Incorrect Predictions

- A false negative (missed abnormality) could delay life-saving treatment
- A false positive could cause unnecessary anxiety or additional testing
- **Mitigation**: Set the classification threshold to heavily favor recall (high sensitivity). Accept more false positives to minimize missed critical cases. The radiologist always makes the final diagnosis.

### Privacy Concerns

- Medical images are protected health information (PHI) under HIPAA
- Models trained on patient data could theoretically memorize and leak patient information
- **Mitigation**: Full de-identification of training data (remove all DICOM metadata containing patient info). Train models in secure, HIPAA-compliant environments. Do not store patient images on external servers.

### Over-Reliance on AI

- Radiologists may develop "automation bias" — trusting the AI's classification and spending less attention on cases marked as "normal"
- **Mitigation**: Train doctors to treat the AI as a helper, not a final decision-maker. Show confidence scores so they know how sure the AI is. Sometimes test the doctors by sending them abnormal cases without the AI flag to make sure they are still paying attention.

### Impact on Users

- If deployed poorly, the system could increase workload rather than reduce it (excessive false alarms)
- Radiologists may feel threatened by AI systems
- **Mitigation**: Involve radiologists in system design and evaluation from day one. Frame AI as a workflow tool that handles triage so they can focus on complex interpretation. Transparent communication about system capabilities and limitations.

### Need for Human Oversight

- AI should never make autonomous clinical decisions without human review
- **Mitigation**: System is designed as "AI-assisted triage" — it reorders the worklist but every image is read by a qualified radiologist. All AI outputs are logged and auditable. A human can override or disable the system at any time.

---

## Task 8: Final Solution Summary

### One-Page Executive Summary

| Component                    | Details                                                                                                                                                                                    |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Domain**                   | Healthcare — Hospital Radiology                                                                                                                                                            |
| **Problem**                  | Chest X-rays are reviewed in FIFO order, causing delays in identifying critical findings. Radiologists face volume overload and fatigue, leading to inconsistent turnaround times.         |
| **Proposed AI Solution**     | An image classification system that automatically triages chest X-rays as normal or abnormal upon arrival, reprioritizing the radiologist's worklist so critical cases are reviewed first. |
| **AI Task Type**             | Image Classification (binary: normal vs. abnormal)                                                                                                                                         |
| **Required Data**            | Chest X-ray images (50,000+ labeled), sourced from hospital PACS or public datasets (NIH ChestX-ray14, CheXpert). Labels derived from radiology reports.                                   |
| **Model**                    | CNN with Transfer Learning — ResNet50 pre-trained on ImageNet, fine-tuned on chest X-ray data. Custom classification head with Global Average Pooling → Dense → Sigmoid.                   |
| **Key Technical Metrics**    | Recall > 95%, AUC > 0.90, Specificity > 80%                                                                                                                                                |
| **Expected Business Impact** | 40%+ reduction in turnaround time for critical findings, 15-20% improvement in reading efficiency, 50%+ reduction in missed critical findings                                              |
| **Key Risks**                | False negatives (missed abnormalities), demographic bias, privacy/HIPAA compliance, automation bias among radiologists                                                                     |
| **Mitigation Plan**          | High-sensitivity threshold, demographic audits, full de-identification, mandatory human review, regular accuracy monitoring, radiologist involvement in design                             |
| **Deployment Model**         | AI-assisted triage integrated into existing PACS/RIS workflow. Not autonomous — every image reviewed by a radiologist. Monthly audits and continuous monitoring.                           |

![Solution Architecture](diagrams/solution_architecture.png)
