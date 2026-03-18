# Matrix Multiplication with Hadoop MapReduce

This repository contains implementations for matrix multiplication using Hadoop MapReduce.

## Project Structure

- `src/main/java/Multiply.java` — main assignment implementation (two MapReduce jobs)
- `src/main/java/Multiple_bonus.java` — bonus implementation (single MapReduce job)
- `M-matrix-small.txt`, `N-matrix-small.txt` — small sparse test inputs
- `solution-small.txt` — expected output for the small test

## Requirements

- Java 8+
- Maven 3+
- Hadoop runtime available in PATH (or use full Hadoop binary path)

## Build

```bash
mvn clean package
```

Expected jar (from `pom.xml`):

- `target/cse6332-P1-0.1.jar`

## Run: Assignment version (`Multiply`)

Args:

1. `args[0]`: matrix `M` input path
2. `args[1]`: matrix `N` input path
3. `args[2]`: intermediate output directory
4. `args[3]`: final output directory

Example:

```bash
rm -rf intermediate output
~/hadoop-3.3.2/bin/hadoop jar target/cse6332-P1-0.1.jar Multiply M-matrix-small.txt N-matrix-small.txt intermediate output
cat output/part-r-00000
```

## Run: Bonus version (`Multiple_bonus`)

Args:

1. `args[0]`: matrix `M` input path
2. `args[1]`: matrix `N` input path
3. `args[2]`: `Mr` (row range size)
4. `args[3]`: `Nc` (column range size)
5. `args[4]`: output directory

Example for provided small matrices (`Mr=4`, `Nc=3`):

```bash
rm -rf output-bonus
~/hadoop-3.3.2/bin/hadoop jar target/cse6332-P1-0.1.jar Multiple_bonus M-matrix-small.txt N-matrix-small.txt 4 3 output-bonus
cat output-bonus/part-r-00000
```

## Validate small test output

```bash
diff -u solution-small.txt output/part-r-00000
```

If `diff` prints no output, results match exactly.

## Push to GitHub

If this repo is not initialized yet:

```bash
git init
git add .
git commit -m "Initial commit: MapReduce matrix multiplication"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main

