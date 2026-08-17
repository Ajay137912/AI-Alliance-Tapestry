# Project Tapestry — M0 Milestone

**Federated Fine-Tuning of Llama 3.1 8B across BharatGen and IIIT-Delhi Nodes**

Distributed training Proof of Concept for [Project Tapestry](https://thealliance.ai/projects/tapestry), the [AI Alliance's](https://thealliance.ai) globally federated platform for co-training frontier open foundation models. This repository documents the M0 milestone work led by BharatGen — the first validation stage establishing that independent organizations can practically collaborate on distributed model training.

---

## Table of Contents

- [Overview](#overview)
- [Motivation](#motivation)
- [Objectives](#objectives)
- [Architecture](#architecture)
- [Methodology](#methodology)
- [Experiments](#experiments)
- [Benchmarking Pipeline](#benchmarking-pipeline)
- [Observability](#observability)
- [Results & Findings](#results--findings)
- [Tools & Infrastructure](#tools--infrastructure)
- [Next Steps](#next-steps)
- [Acknowledgements](#acknowledgements)

---

## Overview

Traditional foundation model training assumes all compute resources are pooled inside a single centralized environment. Project Tapestry rejects that assumption. Instead, it enables institutions, industries, and nations to co-train a shared open base model while retaining full control over their own data, compute, and sovereign derivative models.

The M0 milestone is Tapestry's **initial validation stage**. Rather than building a production-ready federated training platform upfront, M0 answers one fundamental question:

> *Can independent organizations and compute nodes practically collaborate to train and evaluate models through a distributed training framework?*

This repository focuses on the **BharatGen-led Slakshana Proof of Concept**, which establishes the practical foundation for distributed training between independent nodes. The work progresses from framework setup and local validation to multi-GPU scaling and finally to federated training between BharatGen and IIIT-Delhi nodes.

---

## Motivation

The most capable AI models today are concentrated within a small number of companies and regions. Open-weight releases have widened access to model artifacts, but core decisions — training data, architecture, evaluation, alignment — remain concentrated inside the originating institutions.

Federated co-training changes that dynamic. Multiple independent participants contribute compute and training capabilities while remaining separate entities. This introduces new technical challenges:

- How should training be coordinated between independent nodes?
- How should model updates be exchanged?
- How should contributions from different nodes be combined?
- What infrastructure connects participating organizations?
- How does training behave when compute is physically distributed?
- How should datasets be governed across organizations?

M0 addresses these questions through small, measurable proofs of concept rather than attempting to solve the entire problem at once.

---

## Objectives

The M0 milestone has seven broad objectives:

1. Establish the roadmap for M1 and M2 milestones
2. Investigate consortium-based model training approaches
3. Demonstrate two-node distributed pre-training
4. Evaluate frameworks such as Flower Labs for distributed and federated training
5. Execute the BharatGen / Slakshana PoC
6. Establish initial requirements for data management and governance
7. Investigate the potential role of Open Data Spaces in the Tapestry ecosystem

This repository specifically covers **Objective 5**: the BharatGen / Slakshana Proof of Concept.

---

## Architecture

The distributed training architecture progresses through three configurations, each answering a harder question than the last.

### 1. Single-GPU Baseline

```
┌──────────────────────┐
│   Node               │
│   ┌────────┐         │
│   │ H100   │         │   OLMo-1B training on WVS
│   └────────┘         │   Establishes baseline behavior
└──────────────────────┘
```

### 2. Multi-GPU Single-Node

```
┌────────────────────────────────────────────┐
│   Node                                     │
│   ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐    │
│   │ H100 │ │ H100 │ │ H100 │ │ H100 │    │   NVLink interconnect
│   └──────┘ └──────┘ └──────┘ └──────┘    │   Llama 3.1 8B workload
└────────────────────────────────────────────┘
```

### 3. Multi-GPU Multi-Node (Federated)

```
       Project Tapestry
              │
              ▼
       Slakshana Framework
              │
       ┌──────┴──────┐
       │             │
       ▼             ▼
 ┌───────────┐  ┌───────────┐
 │ BharatGen │  │ IIIT-Delhi│
 │   Node    │  │    Node   │
 │           │  │           │
 │  GPU(s)   │  │  GPU(s)   │
 └─────┬─────┘  └─────┬─────┘
       │              │
       └──────┬───────┘
              ▼
      Federated Training
              │
              ▼
      Evaluation & Analysis
```

The critical shift is that compute resources no longer belong to one centralized environment. Each participating node operates independently, while the Slakshana framework coordinates the overall training process.

---

## Methodology

The Slakshana PoC follows a natural progression from simplest to hardest, defined by five stages:

1. **Select the experiment** — identify a training workload of appropriate size and duration
2. **Establish the two-node infrastructure** — provision compute at BharatGen and IIIT-Delhi
3. **Execute the distributed experiment** — run federated training coordinated by Slakshana
4. **Research and evaluate results** — benchmark model behavior before and after training
5. **Document the findings** — feed evidence into M1 planning

The end-to-end validation cycle:

```
Define Experiment
       │
       ▼
Setup Slakshana
       │
       ▼
Validate Local Training
       │
       ▼
Establish Baselines
       │
       ▼
Scale Model / GPU Count
       │
       ▼
Run Distributed PoC
       │
       ▼
Connect Independent Nodes
       │
       ▼
Federated Training
       │
       ▼
Benchmark & Evaluate
       │
       ▼
Document Findings → M1
```

Each stage reduces a different technical uncertainty. Rather than attempting to prove the complete system in one shot, the work progressively answers harder questions: *Can the framework train a model? Can it train a larger one? Can it use multiple GPUs? Can it operate across nodes? Can those nodes belong to different organizations?*

---

## Experiments

### Configuration & Reproducibility

The Slakshana training configuration exposes standard training parameters — learning rate, training and validation datasets, model configuration, hyperparameters, loss function — as configurable inputs. This is essential because distributed training results are only useful when experiments can be repeated with controlled changes.

### Model Scaling

- **Initial validation:** OLMo-1B on a single NVIDIA H100 GPU
- **Stress test:** Llama 3.1 8B Base with an SFT-style workload sized for approximately 2–2.5 hour runs

A sufficiently long training run is intentional. Experiments that complete almost instantaneously provide little information about system stability, resource utilization, logging, checkpointing, or distributed-training behavior. Sustained workloads expose real system characteristics.

### GPU Scaling

| Experiment | Configuration | Purpose |
|---|---|---|
| Experiment 1 | Single GPU | Baseline: training time, GPU utilization, memory, loss progression, throughput, stability |
| Experiment 2 | Two GPUs | Effectiveness of scaling with additional GPU resources |
| Experiment 3 | Multi-GPU | Whether performance and resource utilization remain predictable as the compute environment grows |

### Federated Training

The most important transition in the M0 work is from multi-GPU training within one environment to **federated training between independent nodes**.

Multi-GPU training answers: *Can multiple GPUs cooperate within the same infrastructure?*
Federated training asks the harder question: *Can independent organizations operate separate training nodes and still participate in a common training process?*

For this PoC, the target is federated training between **BharatGen** and **IIIT-Delhi** nodes — the point where local engineering work becomes directly relevant to the larger Tapestry objective.

---

## Benchmarking Pipeline

Model performance is measured both before and after training, using the WVS + IVM benchmark:

```
Base Model → Benchmark → Fine-tuning → Benchmark Again
```

This structure ensures the project measures what training accomplished, not simply that the training script completed successfully.

**Datasets and benchmarks:**

- **WVS (World Values Survey)** — analyzed for questions, expected answers, and cultural context breakdowns. Indian and Australian cultural data extracted specifically.
- **IVM** — paired benchmark for cross-validation of model behavior
- **Multi-persona demographic Q&A pairs** — constructed for data preprocessing and evaluation across demographic identities

The pipeline is designed to be **reproducible** — repeatable evaluation both pre- and post-training, so behavioral changes attributable to fine-tuning can be measured objectively rather than inferred.

---

## Observability

Distributed training experiments require observability beyond a final checkpoint. Every experiment logs through **Weights & Biases (W&B)**:

- Training loss
- Validation loss
- Gradient-related metrics
- Loss curves over time
- Training progress
- Experiment configuration
- Performance measurements

Observability becomes especially important in the federated setting, because failures or performance differences may originate from the training configuration, model, network, compute node, or synchronization mechanism. Comprehensive logging is the only way to distinguish these sources.

---

## Results & Findings

The M0 Slakshana PoC is considered successful if it demonstrates a reproducible end-to-end workflow:

```
Independent Node Setup → Model Training → Distributed/Federated Coordination
        → Model Update Exchange → Evaluation → Documentation
```

**Key evidence collected:**

- Successful execution of the selected training workload
- Successful operation across the intended GPU configurations
- Successful communication between participating nodes
- Successful federated training between BharatGen and IIIT-Delhi
- Training and validation metrics through W&B
- Baseline vs post-training benchmark comparisons on WVS + IVM
- Resource and performance observations
- Identification of limitations and failure modes
- Concrete recommendations for M1

The objective is not simply to show the system runs — it is to determine **what works, what does not, and what needs to change** before the system is scaled further.

---

## Tools & Infrastructure

| Component | Technology |
|---|---|
| **Distributed training framework** | Slakshana |
| **Base models** | OLMo-1B (validation), Llama 3.1 8B (main workload) |
| **Deep learning framework** | PyTorch |
| **Experiment tracking** | Weights & Biases (W&B) |
| **Compute** | NVIDIA H100 GPUs (single-node, multi-node) |
| **Evaluation datasets** | WVS (World Values Survey), IVM |
| **Nodes** | BharatGen, IIIT-Delhi |

**Complementary M0 workstreams** (investigated in parallel, not part of this PoC): Flower Labs federated learning framework, DiLoCo two-node distributed pre-training, consortium training and model merging research, Open Data Spaces integration.

---

## Next Steps

### Completed
- Slakshana framework installation and setup
- Initial training workflow validation
- OLMo-1B baseline training
- Configurable training parameter exposure
- WVS-based evaluation and benchmarking preparation
- Llama 3.1 8B experiment preparation

### In Progress / Upcoming
1. Run Llama 3.1 8B on a single GPU
2. Run the same workload on two GPUs
3. Extend to multi-GPU configurations
4. Coordinate with Slakshana developers on federated setup
5. Establish federated training between BharatGen and IIIT-Delhi nodes
6. Collect training and evaluation metrics across configurations
7. Compare model performance before and after training
8. Document findings and feed into M1
9. Begin M1 hyperparameter tuning based on findings

### Path to M1

M0 is the starting point of Tapestry's journey toward collaborative AI training. The milestone begins with relatively small experiments, but the underlying ambition is much larger: enable organizations with separate infrastructure, resources, and data to participate in advanced AI development without requiring them to become a single centralized training organization.

**The real deliverable of M0 is evidence** — evidence that the infrastructure works, that independent nodes can participate, and that the approach is worth scaling. M1 will build on this foundation with optimization, hyperparameter tuning, improved reliability, and more capable distributed-training experiments.

---

## Acknowledgements

This work is part of **[Project Tapestry](https://thealliance.ai/projects/tapestry)**, an initiative of **[The AI Alliance](https://thealliance.ai)** — a non-profit AI research and open-source technology coalition with over 200 member organizations. Project Tapestry is guided scientifically by **Dr. Yann LeCun** (Turing Award laureate, Chairman of AMI Labs, Professor at NYU).

The BharatGen / Slakshana Proof of Concept is one of five central M0 workstreams, alongside consortium training, two-node distributed pre-training (DiLoCo), Flower Labs evaluation, and data-management requirements.

---

*This README documents the M0 milestone as an exploratory validation stage. The expected output is not a production system, but working proofs of concept, engineering experience, technical measurements, and documented findings that guide the next phase of Tapestry's development.*
