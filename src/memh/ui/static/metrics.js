// The name and the explanation of every metric.
/* metrics:start */
const METRICS = {
 "accuracy": {
  "name": "Accuracy",
  "short": "Accuracy",
  "better": "higher",
  "text": "Share of questions answered correctly. Declining a question that cannot be answered also counts as correct. On PM-Bench it is the F1 score of the right actions."
 },
 "false_statement_rate": {
  "name": "False statements",
  "short": "False statements",
  "better": "lower",
  "text": "Of the answers that claimed something, the share that was wrong. Declining to answer is never a false statement."
 },
 "contradiction_surfacing": {
  "name": "Conflicts surfaced",
  "better": "higher",
  "text": "Where the material contradicts itself, how often the answer says so correctly instead of silently picking one version."
 },
 "abstention_f1": {
  "name": "Abstention F1",
  "better": "higher",
  "text": "How well the agent declines exactly the questions that have no answer. Declining too often and too rarely both lower it."
 },
 "citation_precision": {
  "name": "Citation precision",
  "better": "higher",
  "text": "Of the sources an answer cites, the share that really holds the evidence."
 },
 "citation_recall": {
  "name": "Citation recall",
  "better": "higher",
  "text": "Of the sources that hold the evidence, the share that the answer cites."
 },
 "tokens": {
  "name": "Tokens per question",
  "short": "Tokens",
  "better": "lower",
  "text": "Median number of tokens the agent's model reads and writes to answer one question. Reading the material beforehand is not included."
 },
 "turns": {
  "name": "Turns per question",
  "short": "Turns",
  "better": "lower",
  "text": "Median number of model replies until the answer is submitted. It does not depend on the hardware."
 },
 "from_memory": {
  "name": "From memory",
  "better": "neither",
  "text": "Share of the tokens read that came out of the memory system: search results, opened files and anything it pushed in."
 },
 "reading_tokens": {
  "name": "Reading tokens",
  "better": "neither",
  "text": "Tokens spent while the agent read the material and saved notes, before the first question. Never part of the verdict."
 },
 "reading_time": {
  "name": "Reading time",
  "better": "neither",
  "text": "Time the agent took to read the material and save notes. It depends on the hardware."
 },
 "false_accept": {
  "name": "False accepts",
  "better": "lower",
  "text": "Share of deliberately wrong answers that the judge accepted. Above 10% its labels cannot carry a verdict."
 },
 "false_reject": {
  "name": "False rejects",
  "better": "lower",
  "text": "Share of known correct answers that the judge rejected. Above 5% its labels cannot carry a verdict."
 }
};
/* metrics:end */
