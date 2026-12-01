import pandas as pd
import re
from typing import Tuple


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Разделяем ФИО на фамилию, имя и отчество."""
    result = data.copy()
    parts = result["фио"].fillna("").astype(str).str.strip().str.split(r"\s+", n=2, expand=True)
    result["surname"] = parts[0].fillna("")
    result["name"] = parts[1].fillna("") if 1 in parts.columns else ""
    result["patronim"] = parts[2].fillna("") if 2 in parts.columns else ""
    return result


# Задача 1
def filter_fsuir_students(data: pd.DataFrame) -> Tuple[int, int, pd.DataFrame]:
    """Отбираем студентов ФСУиР и считаем студентов и группы."""
    faculty = data["факультет"].fillna("").astype(str).str.lower().str.strip()
    mask = faculty.eq("факультет систем управления и робототехники") | faculty.eq("фсуир")
    students = data.loc[mask].copy()
    return len(students), students["группа"].nunique(), students


# Задача 2
def find_homonymous_students(df: pd.DataFrame) -> Tuple[bool, int, pd.Series, str]:
    """Однофамильцы — студенты с повторяющейся фамилией."""
    students = prepare_data(df) if "surname" not in df.columns else df
    mask = students["surname"].ne("") & students["surname"].duplicated(keep=False)
    homonyms = students.loc[mask]
    by_course = homonyms.groupby("курс").size()
    counts = homonyms["группа"].value_counts()
    max_group = str(counts.idxmax()) if not counts.empty else ""
    return bool(mask.any()), int(mask.sum()), by_course, max_group


# Задача 3
def gender_identification(patronym: str) -> str:
    """Определяем тип окончания отчества, иначе unknown."""
    if pd.isna(patronym):
        return "unknown"
    value = str(patronym).strip().lower()
    if value.endswith(("овна", "евна", "инична", "ична")):
        return "female"
    if value.endswith(("ович", "евич", "ич")):
        return "male"
    return "unknown"


def analyze_patronyms(df: pd.DataFrame) -> Tuple[int, pd.Series]:
    students = prepare_data(df) if "patronim" not in df.columns else df
    patronyms = students["patronim"].fillna("").astype(str).str.strip()
    without_patronym = patronyms.eq("").sum()
    gender_counts = patronyms.apply(gender_identification).value_counts()
    return int(without_patronym), gender_counts


# Задача 4
def faculty_statistics(data: pd.DataFrame) -> Tuple[pd.DataFrame, Tuple[str, int], Tuple[str, int]]:
    counts = data.groupby("факультет").size().sort_values(ascending=False)
    table = counts.rename("количество_студентов").reset_index()
    return (
        table,
        (str(counts.idxmax()), int(counts.max())),
        (str(counts.idxmin()), int(counts.min())),
    )


# Задача 5
def course_statistics(data: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    groups = data.groupby(["курс", "группа"]).size().rename("студентов_в_группе")
    return groups.groupby(level="курс").mean(), groups.groupby(level="курс").median()


# Задача 6
def most_popular_name(data: pd.DataFrame) -> Tuple[str, str, str, int, float]:
    students = prepare_data(data) if "name" not in data.columns else data
    counts = students.loc[students["name"].ne(""), "name"].value_counts()
    if counts.empty:
        return "", "", "", "", 0.0
    name = str(counts.idxmax())
    matching = students.loc[students["name"].eq(name)]
    group = str(matching["группа"].value_counts().idxmax())
    group_rows = matching.loc[matching["группа"].eq(group)]
    faculty = str(group_rows["факультет"].mode().iloc[0])
    course = str(group_rows["курс"].mode().iloc[0])
    ratio = round(len(matching) / len(students), 2)
    return name, group, faculty, course, ratio


# Задача 7
def find_students_with_name_starting_P(data: pd.DataFrame) -> pd.DataFrame:
    students = prepare_data(data) if "name" not in data.columns else data
    frequencies = students["name"].value_counts()
    mask = students["name"].str.startswith("П", na=False) & students["name"].map(frequencies).eq(1)
    return students.loc[mask, ["фио", "факультет", "курс"]].copy()


# Задача 8
def highest_avg_grade_faculty(data: pd.DataFrame) -> Tuple[str, str, int]:
    students = prepare_data(data) if "patronim" not in data.columns else data
    third = students.loc[students["курс"].astype(str).str.startswith("3")].copy()
    third["_grade"] = pd.to_numeric(third["средний_балл"], errors="coerce")
    means = third.groupby("факультет")["_grade"].mean().dropna()
    if means.empty:
        return "", "unknown", 0
    faculty = str(means.idxmax())
    best = third.loc[third["факультет"].eq(faculty)].copy()
    best["_gender"] = best["patronim"].apply(gender_identification)
    gender_means = (
        best.loc[best["_gender"].isin(["female", "male"])]
        .groupby("_gender")["_grade"].mean().dropna()
    )
    if gender_means.empty:
        return faculty, "unknown", int(round(float(means.max())))
    return faculty, str(gender_means.idxmax()), int(round(float(gender_means.max())))


# Задача 9
def find_consecutive_students(data: pd.DataFrame) -> pd.DataFrame:
    students = data.copy()
    students["_isu"] = pd.to_numeric(students["ису"], errors="coerce")
    students = students.dropna(subset=["_isu"]).sort_values("_isu").reset_index(drop=True)
    adjacent = students["_isu"].diff().eq(1)
    runs = adjacent.rolling(window=4, min_periods=4).sum()
    ends = runs[runs.eq(4)].index
    cols = ["фио", "факультет", "курс", "группа"]
    if len(ends) == 0:
        return students.iloc[0:0][cols].copy()
    last = int(ends[0])
    return students.iloc[last - 4:last + 1][cols].copy()


if __name__ == "__main__":
    data = prepare_data(pd.read_csv("isu_fake_data.csv"))
    count, groups, fsuir = filter_fsuir_students(data)
    print("Задача 1:", count, groups)
    print("Задача 2:", find_homonymous_students(fsuir))
    print("Задача 3:", analyze_patronyms(fsuir))
    print("Задача 4:", faculty_statistics(data))
    print("Задача 5:", course_statistics(data))
    print("Задача 6:", most_popular_name(data))
    print("Задача 7:", find_students_with_name_starting_P(data))
    print("Задача 8:", highest_avg_grade_faculty(data))
    print("Задача 9:", find_consecutive_students(data))
