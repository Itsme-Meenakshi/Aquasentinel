# AquaSentinel development guide

AquaSentinel is a final-year BTech Artificial Intelligence and Data Science major project (Group 15, MITS Kochi). It predicts pufferfish bycatch risk before central Kerala ring-seine hauls, recognizes pufferfish in camera images and video, and supports a statistical Digital Twin. Aim for scientifically reliable, explainable and practical results for the project demonstration. The historical haul data covers the central coast around Kochi.

The existing Python application combines CMFRI historical haul analysis, NOAA OISST integration, chronological model comparison, scenario risk estimates and uncertainty intervals, human-reviewed haul reporting, Twin version history, CNN image recognition, video event recognition, and a Streamlit dashboard. Preserve the existing implementation and field-laptop CPU compatibility.

Read [PROJECT_STATUS.md](PROJECT_STATUS.md) for current evidence and blockers, [README.md](README.md) for entry points, and [the experiment protocol](docs/experiment_protocol.md) for evaluation design. The Phase 1 references are [the audit](reports/project_audit.md) and [baseline metrics](reports/baseline_metrics.json).

## Roadmap

| Phase | Scope |
| --- | --- |
| 0 | Master development instructions |
| 1 | Repository audit and baseline evaluation |
| 2 | Dataset cleaning, domain bias correction and data preparation |
| 3 | Occurrence prediction optimization and environmental feature integration |
| 4 | Camera model training and optimization |
| 5 | Explainable AI, Grad-CAM and uncertainty estimation |
| 6 | Object detection, subject to annotated dataset availability |
| 7 | Camera and Digital Twin integration with human verification |
| 8 | Spatial and temporal risk visualization |
| 9 | Experimental multimodal fusion, subject to paired data availability |
| 10 | Streamlit dashboard improvements |
| 11 | Final testing, scientific evaluation and documentation |

## Mandatory development rules

1. Extend the existing project. Do not rebuild it from scratch.
2. Preserve working features.
3. Inspect existing code before modifying it.
4. Maintain backward compatibility wherever possible.
5. Preserve original datasets, models and baseline reports. Write new experimental outputs separately.
6. Use Git checkpoints before major changes. Check the working tree and keep unrelated changes and private material out of checkpoints.
7. Do not fabricate datasets, evaluation metrics or experimental results.
8. Prevent leakage. Evaluate haul models chronologically using only pre-haul features. Keep duplicate and related camera observations together when splitting data.
9. Prioritize genuine real-world generalization over headline accuracy. Keep boat-deck and underwater training data and models separate.
10. Use metrics appropriate for class imbalance, including precision, recall, F1, average precision, ROC-AUC and calibration.
11. Maintain independent test datasets. Keep them out of training and model selection.
12. Maintain compatibility with the existing CPU-based Python environment (Phase 1 used Python 3.11.9).
13. Do not automatically install or upgrade unnecessary dependencies.
14. Require human verification before any camera prediction can update a Digital Twin record.
15. Run relevant tests after each development phase and record the results.
16. Document each significant modification and update PROJECT_STATUS.md as evidence changes.
17. Do not push private datasets to public repositories.
18. Work on one development phase at a time.
19. Stop after each phase and wait for the project owner's approval before starting the next.
20. Inspect the repository efficiently. Use focused checks and existing reports before rerunning expensive workflows.
