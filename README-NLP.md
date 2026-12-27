# SADA Shield | AIE241 Arabic fraud classifier

Start at [nlp.py](nlp.py). Four # %% sections cover the full text path, from an Arabic transcript to evidence and evaluation. Classroom mode runs independently of the microphone, GPU, remote services and web stack.

## Presentation using existing weights

For the university laptop, use the project’s Python 3.11 environment with `apps/api/requirements-dev.txt` installed. From the repository root choose one option.

```powershell
.\.venv\Scripts\python nlp.py --saved --interactive
.\.venv\Scripts\python demo.py --saved
```

The first command runs the verification and accepts text. The second serves the local text UI at http://127.0.0.1:8765/ until Ctrl+C. The [notebook](nlp.ipynb) defaults to `USE_SAVED = True`. Run the first four code cells in order with the repository root as the working directory. Each saved route uses the same read-only verifier. The main application exposes the same model at [NLP Explorer](http://127.0.0.1:3000/nlp). The illustrative request produces a 1 × 9,224 vector with six nonzero entries in the saved model. The smaller classroom model below has a different vocabulary.

[verify_nlp.py](verify_nlp.py) checks both the original ASLC workbook at `apps/api/data/aslc448/arabic_scam_dataset_complete.xlsx` and the original private `apps/api/data/models/fraud-baseline.joblib`. It checks the trusted digest before deserialization, compares all split IDs and verifies every row’s preprocessing, sparse features, prediction and top linear effects against the app. It also checks that the intercept and all signed terms reconstruct the decision. Missing artifacts stop the run. Never load an untrusted joblib.

For a clean public checkout, the classroom mode below is self-contained. Set `USE_SAVED = False` in the first notebook code cell only to run that exercise. Both classroom mode and the optional `--aslc` ablation **fit** in-memory demonstration models. For a no-training presentation, use the saved commands above. The recorded classroom output shipped with the educational branch.

## Present inside the original website

For a running SADA installation with a trusted ASLC baseline, open [Fraud NLP](http://127.0.0.1:3000/modules/fraud-nlp). On a fresh clone, see [the application setup](README.md) and supply the trusted private baseline to enable prediction. Ask the examiner to enter a fictional Arabic message. Predict its label, click Analyze transcript, then Keep result and compare. Rephrase it as a warning, analyze again and discuss the score change in percentage points. The app compares results only when their model IDs match. Clear all resets both messages. Clear History separately before handing the keyboard to the next person.

Run `python nlp.py --site --interactive` to send the same Arabic text to the existing Next.js proxy on port 3000. This returns the website model ID, label, score and supporting terms. No student exercise model is substituted on an error. The separate 32-example classroom exercise below exposes intermediate values. For the project training split use `--aslc` on the full checkout.

### Four code sections

1. Lectures 1–2. Intent, regex cleanup, normalization, preserving negation and preventing overlap.
2. Lectures 2–3. Tokenization, raw word counts, adjacent pairs and sublinear TF-IDF. Only TF-IDF enters the classifier. The trace also lists unseen words.
3. Sparse feature weights, logit, sigmoid and the decision boundary. Contrast with learned contextual representations. The linear classifier does not use attention.
4. Fixed-split comparison, confusion matrix, scam precision and recall, macro F1 and the website client. Explain both false positives.

## Clean setup

Use Python 3.11 and start from the folder containing this guide. If the project virtual environment already has the API development requirements, use its interpreter directly. The commands below are for the separate classroom exercise.

~~~powershell
py -3.11 -m venv .venv-nlp
.\.venv-nlp\Scripts\python -m pip install -r requirements-nlp.txt
.\.venv-nlp\Scripts\python -m unittest -v test_nlp
.\.venv-nlp\Scripts\python nlp.py --interactive
~~~

On Linux or macOS use python3.11 -m venv .venv-nlp and replace the Windows interpreter path above with .venv-nlp/bin/python. For an optional notebook, open nlp.ipynb in a Jupyter kernel with these packages and run from this folder. No notebook installation is needed for the CLI.

## Two distinct runs

1. **Classroom diagnostic.** Run python nlp.py with the appropriate interpreter. The 32 training and 16 test utterances are original AI-assisted fictional examples embedded in the script, including reported speech. No external file or personal data is needed. Do not characterize these as real calls. The default example expects scam. Both variants score 14/16 with matrix [[6,2],[0,8]] and 0.8730 macro F1. Expect a 1 by 319 vector with 7 nonzero features and a scam score near 0.5916. See [the recorded output](example-output.txt). Numeric rounding may vary. Empty or wholly unknown features yield abstain. Enter a new Arabic sentence at the prompt, then press Enter on an empty line to exit.
2. **Optional historical refit.** Use the full branch. Follow [the verified workbook instructions](docs/phase-1a.md) to obtain ASLC-448 v5 from [Mohammed Tawfik, Mendeley Data](https://data.mendeley.com/datasets/p384bgyzz3/5), CC BY 4.0. Place the unchanged workbook under apps/api/data/aslc448/arabic_scam_dataset_complete.xlsx. Run python nlp.py --aslc --interactive from the repository root. This imports the project hash check and grouped split, fits from 267 rows, skips the 90 validation rows and scores 91 historical test rows. The project previously reported 91/91 for the word + pair model. The small exercise and ASLC use different vocabularies. No fallback will replace a missing workbook. Do not tune on the test cases.

## Local presentation

Run python demo.py and visit http://127.0.0.1:8765/ with the server running. Use python demo.py --aslc for the verified dataset on a full checkout. Try a direct request and a quoted warning, then enter an unseen fictional example from the examiner. Click Analyze text after editing. Do not enter private data. Stop with Ctrl+C. This loopback server is for local presentations only.

## Model and checks

- NFKC, case folding, Arabic character normalization, speaker prefix removal and digit masking. Keep negation. No stemming. Only text enters the classifier.
- Sublinear word TF-IDF plus balanced logistic regression, liblinear, C=1, max_iter=1000, seed 42, default decision boundary. Change only the upper n-gram size from 1 to 2. Fit IDF on train only. Report common coverage and score on that intersection.
- Class order is not_scam, scam. Matrix rows are truth. Positive contributions increase the scam logit. The score is not calibrated for live calls.
- The warning and past report are false positives. Word pairs cannot reliably resolve quotation scope. A future evaluation should use independently annotated matched pairs and unseen speakers.
- The regression tests check normalization, data separation, abstention, shape, the observed matrices and loopback requests. The notebook reuses the script. The classroom script does not write weights or change the application.
- AI assistance included drafting code, fictional examples, test cases, and explanatory text. The held-out classroom cases share authorship with training examples. They are a controlled teaching exercise.
- Library references: [TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) and [F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).

## Optional lecture exercises

Run `python nlp.py --course` for the classroom trace. In the notebook, run all five code cells in order, including the optional last exercise. The notebook defaults to the verified saved model. Choose the same saved vocabulary in the CLI with `python nlp.py --saved --course` or run `python nlp.py --site --interactive` for the live website scores. Site mode uses only the configured application and reports an unavailable service or unsupported input explicitly. See [the captured output](course-example.txt). You can also supply two Arabic sentences with `--text` and `--other`.

- Lecture 4. For the second word, `context_examples` constructs CBOW and skip-gram training examples from its neighbors. It fits no embedding model.
- Lecture 5, slide 27. `lexical_similarity` compares two sparse TF-IDF vectors in the same vocabulary. The request and its quoted warning score 0.776099 by cosine in the classroom exercise. On the original saved vectorizer the same normalized texts have cosine 0.823010. The classifier flags both. Cosine measures shared terms and does not enter the prediction. A zero vector gives an undefined cosine (null).
- Lectures 6 and 7. Attention lets a decoder use different encoder states per step. In self-attention, the query, keys and values come from one sequence. `attention_example` uses a fixed three-word example and identity projections. Row two of softmax(QKᵀ / √2) is approximately [0.248255, 0.503490, 0.248255]. Multiplying by V gives [0.751745, 0.751745]. These numbers illustrate the mechanism only. No attention is extracted from the app or used by logistic regression.
- Final Revision, slides 71–75. For the classroom matrix [[6,2],[0,8]], scam precision is 8/10, recall is 8/8, and accuracy is 14/16. Macro F1 gives both labels equal weight.
