# DataPilot AI — two-minute demo recording script

**Recording setup:** use the local React UI at `http://127.0.0.1:5173`, with FastAPI running on port `8787`. Use a small, non-sensitive CSV/Excel sample so the entire run is visible within two minutes. Keep the final generated run and Excel workbook ready in a second tab in case the live run takes longer.

| Time | On-screen action | Narration |
| --- | --- | --- |
| 0:00–0:12 | Open the DataPilot AI upload page. | “DataPilot AI takes messy CSV, Excel, and multi-table ZIP data and returns an auditable analysis pack.” |
| 0:12–0:27 | Select a small dataset, show the selected file and start analysis. | “The upload is staged locally. The run reports each pipeline stage and validates the detected tables and relationships.” |
| 0:27–0:43 | Show pipeline progress, data-quality score, and quarantine count. | “The pipeline profiles data, flags quality issues, and keeps rule-breaking rows in quarantine with reasons instead of silently deleting them.” |
| 0:43–1:02 | Open overview and dashboard visuals. Point to trend, segment, and delivery/category or cohort panels if supported by this dataset. | “Incomplete boundary periods are kept out of growth and anomaly comparisons. Detected business fields drive the charts and metrics; unsupported sections are omitted.” |
| 1:02–1:18 | Open the cleaned data preview and schema/model view. | “I can inspect the output rows, detected data types, and validated table relationships before using the results.” |
| 1:18–1:36 | Open the Excel workbook and change a yellow dropdown filter; show KPI/chart updates. | “The Excel dashboard uses formula-based controls and native charts. Changing a filter updates the summary in Excel.” |
| 1:36–1:52 | Open the PDF/DOCX report and notebook/SQL output. | “The report embeds charts and explains the findings. The SQL and notebook make key calculations reproducible.” |
| 1:52–2:00 | Download the deliverables ZIP and show its manifest/file list. | “A single ZIP packages the run outputs for review or handoff. DataPilot AI keeps the evidence and assumptions alongside the recommendations.” |

Before publishing, replace this note with the Loom/video URL and confirm that the recording contains only non-sensitive sample data.
