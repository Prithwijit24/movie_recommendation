import marimo

__generated_with = "0.15.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import polars as pl
    import duckdb as dd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from rich import print as rprint
    from IPython.display import display, Markdown
    import bs4
    import sklearn
    import sktime
    return Markdown, display, mo, pl


@app.cell
def _():
    data_dir = '../data/'
    tmdb_dir = data_dir + 'tmdb/'
    movielens = data_dir + 'movielens_20m/'
    return movielens, tmdb_dir


@app.cell
def _(pl, tmdb_dir):
    credit_df = pl.read_csv(tmdb_dir + 'tmdb_5000_credits.csv')
    credit_df.head()
    return (credit_df,)


@app.cell
def _():
    # [len(credit_df['crew'][i]) for i in range(100)]
    return


@app.cell
def _(credit_df, pl):
    from io import StringIO
    pl.read_json(StringIO(credit_df['cast'][1]))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""### **MovieLens Dataset**""")
    return


@app.cell
def _(movielens, pl):
    rating_df = pl.read_csv(movielens + 'rating.csv')
    link_df = pl.read_csv(movielens + 'link.csv')
    movie_df = pl.read_csv(movielens + 'movie.csv')
    tag_df = pl.read_csv(movielens + 'tag.csv')
    genome_scores_df = pl.read_csv(movielens + 'genome_scores.csv')
    genome_tags_df = pl.read_csv(movielens + 'genome_tags.csv')
    return (
        genome_scores_df,
        genome_tags_df,
        link_df,
        movie_df,
        rating_df,
        tag_df,
    )


@app.cell
def _(Markdown, display, link_df, movie_df, rating_df, tag_df):
    display(Markdown("<span style='color:lightgreen; font-weight:bold; font-size:18px;'>Rating Dataset</span>"))
    display(rating_df.head(2))
    display(Markdown("<span style='color:orange; font-weight:bold; font-size:18px;'>Link Dataset</span>"))
    display(link_df.head(2))
    display(Markdown("<span style='color:pink; font-weight:bold; font-size:18px;'>Movie Dataset</span>"))
    display(movie_df.head(2))
    display(Markdown("<span style='color:yellow; font-weight:bold; font-size:18px;'>Tag Dataset</span>"))
    display(tag_df.head(2))
    return


@app.cell
def _(Markdown, display, genome_scores_df, genome_tags_df):
    display(Markdown("<span style='color:yellow; font-weight:bold; font-size:18px;'>Genome Scores Dataset</span>"))
    display(genome_scores_df.shape)
    display(genome_scores_df.head())
    display(Markdown("<span style='color:lightgreen; font-weight:bold; font-size:18px;'>Genome Tags Dataset</span>"))
    display(genome_tags_df.shape)
    display(genome_tags_df.head())
    return


@app.cell
def _(genome_scores_df, genome_tags_df):
    genome_df = genome_scores_df.join(genome_tags_df, on='tagId', how='left')
    genome_df.head()
    return (genome_df,)


@app.cell
def _(genome_df, movie_df):
    movie_genome_df = movie_df.join(genome_df, on = ['movieId'], how='left')
    movie_genome_df.head(10)
    return (movie_genome_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""### **Content Based Filtering** ###""")
    return


@app.cell(hide_code=True)
def _(movie_genome_df):
    movie_genome_df.pivot(values='relevance', index=['movieId', 'title', 'genres'], on=['tag'])
    return


@app.cell
def _(movie_genome_df, pl):
    movie_genome_df.filter(pl.col('movieId') == 101739).sort('relevance', descending=True)
    return


@app.cell
def _(movie_genome_df, pl):
    movie_genome_df.filter(pl.col('title').str.ends_with('(2013)') & (pl.col('genres') == 'Horror')).pivot(values='relevance', index=['movieId', 'title', 'genres'], on=['tag'])
    return


@app.cell
def _(movie_genome_df, pl):
    movie_genome_df.filter(pl.col('tag').is_null()).unique('title')
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
