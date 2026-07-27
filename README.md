# Playground Series S6E7 — Student Health Classification

This project is my first attempt at tackling a Kaggle competition, specifically their Playground Series. Check out my performance here: https://www.kaggle.com/competitions/playground-series-s6e7

## Overview

The competition was a classification challenge, specifically using 15 numerical and categorical features to classify students as "at-risk," "unhealthy," or "fit."

While the architecture of choice for tabular data of this kind tends to be random forests and that kind of thing, since I had just learned how to implement an MLP, I decided to try that out instead.

It was a good chance to expand my capabilities in ML across a larger segment of the pipeline. I preprocessed the data using pandas, built the model (Linear, BN, Tanh), and fine-tuned it using Optuna TPE.

## What I Learned

A couple things I learned beyond this: what `bal_accuracy_score` is, and how different measurements of loss and reward can affect the way you train a model. Additionally, implementing a majority of the data processing steps by hand, as seen in `preprocessing.py`, gave me perspective on the nuances of data cleaning, as there are a variety of decisions I could have taken differently that would have shifted what my model got before I even trained it.

## Results

I achieved a `bal_accuracy_score` of 0.9468, with the honest ceiling being around 0.9509. My position as well as these scores will be updated once the competition closes and the larger dataset is reintroduced.

## Next Steps

For future models, I would like to deepen my understanding of Bayesian optimization — maybe work through it manually, or at least break apart its big processes. This will allow me to approach it with a better understanding of the process, and how to balance its strengths and weaknesses. I found that a certain level of depth with my other steps, especially building and diagnosing the model, were significantly easier since I had much more depth in them, including manual backprop and broadcasting.

MLPs are really interesting! I hope I get to apply more of them in the future.
