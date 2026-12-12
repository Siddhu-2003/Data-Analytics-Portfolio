# Project 3 - IMDB Movies Database Analysis (SQL)

**Question:** answer 13 business-style questions about movies and directors using MySQL.

**Tools:** MySQL, MySQL Workbench.

## Data
Database `project_movie_database` with two related tables: `movies` (47 records) and `directors` (2,349 records), joined on `directors.id = movies.director_id`. Provided by DataMites and not included here.

## What the queries cover
Selecting and counting rows, filtering with `IN` and `LIKE`, `ORDER BY` with `LIMIT` / `OFFSET`, `JOIN`, `GROUP BY` and `HAVING`, aggregations, and subqueries (for example the most bankable movies and directors, where profit = revenue - budget, top-rated movies since 2000, and the director with the most films). Ties are handled explicitly with a `MAX()` subquery instead of `LIMIT 1`.

## Files
- `imdb_queries.sql` - all queries, numbered Q1 to Q13
- `Query_Answers.docx` - answers with explanations
- `screenshots/` - the MySQL Workbench result of each question
