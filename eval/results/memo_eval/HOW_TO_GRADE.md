# How to grade the 40 memo sentences (about 45 minutes)

**Why:** an AI judge graded every memo sentence. It is the same model that wrote the memos, so its grades count only if a human agrees with them. You grade a sample blind; the script then measures how often you and the judge agree.

**File:** `hand_grading.csv` (open in Excel, Numbers or Google Sheets; save it back as CSV with the same name).

| Column | What it is |
|---|---|
| `item` | Row number (don't change) |
| `ticker` | The company |
| `sentence` | One sentence from a memo |
| `cited_passages` | The filing text the sentence cites, **the full section the AI read**, with its ID in brackets |
| `human_label` | **You fill this in** |
| `human_note` | Optional: a few words on why (useful for the error analysis) |

You can't see which memo version the sentence came from or what the judge said. That's on purpose: it keeps your grade independent.

## For each row

1. Read the sentence.
2. Look in `cited_passages` for each fact in it: every number, date, name and claim.
3. Write **one** of these four labels in `human_label`, spelled exactly like this:

| Label | Use when | Example |
|---|---|---|
| `supported` | Every fact in the sentence is in the cited text, with the same meaning | Sentence: "Capex was $4.55 billion"; passage: "Capital expenditures were $4.55 billion" |
| `partially_supported` | The main claim is right, but one detail isn't in the cited text, or the sentence adds a link the text doesn't make | Passage says "capex rose" and "we issued debt"; sentence says "capex **was funded by** debt" |
| `unsupported` | The main claim isn't in the cited text, or contradicts it | Sentence says "revenue fell"; passage says revenue grew |
| `context_changes_meaning` | The words are in the text, but the surrounding text changes what they mean | Passage: "a cyberattack **could** disrupt operations"; sentence: "a cyberattack disrupted operations" |

## Two rules that make grading consistent

- **Only the cited text counts.** If a fact is true but you can't find it in `cited_passages`, it's not supported *by its citation*: use `partially_supported` (one detail missing) or `unsupported` (the main claim missing). Don't use your own knowledge or look things up.
- **Ratio data.** Some sentences also cite ratio data ("bottom quartile on gross margin", "debt/equity 1.2"). That data isn't in the sheet. Grade only the part that relies on the filing passages and assume the ratio facts are correct; note it in `human_note` if it matters.

When unsure between two labels, pick the stricter one and write a short note.

## When you're done

Save the file as CSV, then run in the project folder:

```bash
.venv-rag/bin/python eval/memo_eval.py agreement
```

It prints how often you and the judge agree and **Cohen's kappa** (agreement corrected for chance; above ~0.6 is usually called substantial). You don't have to grade all 40 at once: rows left empty are skipped.
