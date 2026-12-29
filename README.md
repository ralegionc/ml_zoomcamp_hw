# Machine Learning Zoomcamp: my homework

These are my worked answers to the homework of **ML Zoomcamp**, a free course by Alexey Grigorev. They're kept here as a record of learning, not as a finished project.

## What's in them

**Homework 1: tables.** Loading a file of 9,704 cars with pandas, counting missing values, filling them in, and then doing a small linear regression **by hand with matrix algebra**, rather than calling a library. It looks forbidding and it's four lines:

```python
XTX = X.T.dot(X)
w = np.linalg.inv(XTX).dot(X.T).dot(y)
```

That's the formula every linear regression uses underneath.

**Homework 2: splitting and regularisation.** Splitting the same data into three parts: 60% to learn from, 20% to tune on, 20% kept for the end. Two ways of filling the gaps are compared, and filling with the average does much better: the error falls from 45.9 to 24.1. Then **regularisation**, which means adding a small number along the diagonal of the matrix before inverting it. It keeps the model from chasing the data too closely, and it also saves you when the matrix can't be inverted at all.

**Homework 4: judging a classifier.** Predicting who signs up for a course. The measure is **AUC**: the chance that a randomly chosen person who did sign up is scored above one who didn't. 0.5 is a coin toss. Of the single columns, "how many courses they viewed" is the best at 0.76. Then a logistic regression on everything, and a look at precision and recall, which are the two things accuracy hides.

## Try it yourself

```bash
git clone https://github.com/ralegionc/ml_zoomcamp_hw
```

Open any of the three notebooks in Jupyter and run from the top. You need `pandas`, `numpy`, `scikit-learn`, `matplotlib` and `seaborn`. The data downloads itself from the course's own repository, so nothing has to be fetched by hand.

If you're learning this yourself, the course is free and public: [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp). Doing the homework yourself first is worth far more than reading mine.

## What this is not

- **It's homework,** so it answers set questions and doesn't tell a story.
- **The data is made for teaching,** not taken from the world.
- **Nothing here is tuned or polished.** There are rough edges, and a few cells that didn't work the first time are still visible.

## Finding your way around

| Notebook | What it covers |
|---|---|
| `Homework.ipynb` | pandas, and linear regression by hand |
| `Homework2.ipynb` | splitting, filling gaps, regularisation |
| `Homework4.ipynb` | AUC, logistic regression, precision and recall |

Start with the first.
