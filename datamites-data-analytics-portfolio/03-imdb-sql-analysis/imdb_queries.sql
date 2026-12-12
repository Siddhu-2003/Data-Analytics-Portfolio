-- PRSQL-01 IMDB Movies - SQL queries (MySQL Workbench)
-- Database: project_movie_database   (tables: movies, directors)
-- Name: UDATHA SIDDHARDHA | Enrollment Number: ER1156163062026530 | Candidate Unique Number: CA06202663491
-- Join rule from the brief: directors.id = movies.director_id
-- bankable = revenue - budget (profit); gender = 1 means female

USE project_movie_database;

-- Q1. Can you get all data about movies?
SELECT * FROM movies;

-- Q2. How do you get all data about directors?
SELECT * FROM directors;

-- Q3. Check how many movies are present in IMDB.
SELECT COUNT(*) AS total_movies FROM movies;

-- Q4. Find these 3 directors: James Cameron ; Luc Besson ; John Woo
SELECT * FROM directors
WHERE name IN ('James Cameron', 'Luc Besson', 'John Woo');

-- Q5. Find all directors with name starting with S.
SELECT * FROM directors
WHERE name LIKE 'S%'
ORDER BY name;

-- Q6. Count female directors.
SELECT COUNT(*) AS female_directors
FROM directors
WHERE gender = 1;

-- Q7A. Find the name of the 10th first women directors?
-- Q7B. The first 10 women directors
SELECT name
FROM directors
WHERE gender = 1
ORDER BY id
LIMIT 10;

-- Q7B. The 10th woman director only
SELECT name
FROM directors
WHERE gender = 1
ORDER BY id
LIMIT 1 OFFSET 9;

-- Q8. What are the 3 most popular movies?
SELECT title, popularity
FROM movies
ORDER BY popularity DESC
LIMIT 3;

-- Q9. What are the 3 most bankable movies?
SELECT title, budget, revenue, (revenue - budget) AS profit
FROM movies
ORDER BY profit DESC
LIMIT 3;

-- Q10. What is the most awarded average vote since the January 1st, 2000?
SELECT title, vote_average, vote_count, release_date
FROM movies
WHERE release_date >= '2000-01-01'
  AND vote_average = (SELECT MAX(vote_average)
                      FROM movies
                      WHERE release_date >= '2000-01-01')
ORDER BY title;

-- Q11. Which movie(s) were directed by Brenda Chapman?
SELECT m.id, m.title, m.release_date, d.name AS director
FROM movies m
JOIN directors d ON m.director_id = d.id
WHERE d.name = 'Brenda Chapman';

-- Check: is she in the directors table?
SELECT id, name, gender FROM directors
WHERE name = 'Brenda Chapman';

-- Q12. Which director made the most movies?
SELECT d.name AS director, COUNT(*) AS movies_directed
FROM movies m
JOIN directors d ON m.director_id = d.id
GROUP BY d.id, d.name
HAVING COUNT(*) = (SELECT MAX(c)
                   FROM (SELECT COUNT(*) AS c
                         FROM movies
                         GROUP BY director_id) t)
ORDER BY d.name;

-- Q13. Which director is the most bankable?
SELECT d.name AS director,
       COUNT(*) AS movies,
       SUM(m.revenue - m.budget) AS total_profit
FROM movies m
JOIN directors d ON m.director_id = d.id
GROUP BY d.id, d.name
ORDER BY total_profit DESC
LIMIT 1;

-- Extra. Both tables merged (as the brief's note describes): movies joined to directors
SELECT m.title, d.name AS director, m.budget, m.revenue, m.vote_average
FROM movies m
JOIN directors d ON m.director_id = d.id
ORDER BY m.title
LIMIT 10;;
