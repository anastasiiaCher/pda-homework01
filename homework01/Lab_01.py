import pandas as pd
from typing import Tuple


# Задача 1
def filter_fsuir_students(data: pd.DataFrame) -> Tuple[int, int, pd.DataFrame]:
    """
    Создает подвыборку студентов факультета систем управления и робототехники (ФСУиР).
    Возвращает количество таких студентов, количество уникальных групп и отфильтрованный датасет.
    """

    fsuir = data[data["факультет"] == "факультет систем управления и робототехники"]
    num_students = len(fsuir)
    num_groups = fsuir["группа"].nunique()
    return num_students, num_groups, fsuir

# Задача 2
def find_homonymous_students(df: pd.DataFrame) -> Tuple[bool, int, pd.Series, str]:
    """
    Проверяет наличие однофамильцев на ФСУиР, их количество, распределение по курсам
    и определяет группу с наибольшим числом однофамильцев.
    """
    counts = df["surname"].value_counts()
    homonym_surnames = counts[counts >= 2].index

    homonyms = df[df["surname"].isin(homonym_surnames)]

    has_homonyms = len(homonyms) > 0
    total_homonyms = len(homonyms)
    per_course = homonyms.groupby("курс").size().sort_index()

    if len(homonyms) > 0:
        max_group = homonyms.groupby("группа").size().idxmax()
    else:
        max_group = ""

    return has_homonyms, total_homonyms, per_course, max_group
    


# Задача 3
def gender_identification(patronym: str) -> str:
    """
    Определяет пол по отчеству. Возвращает пол: female/male/unknown.
    """
    if patronym is None or pd.isna(patronym):
        return "unknown"

    p = str(patronym).strip().lower()
    if not p:
        return "unknown"

    last = p.split()[-1]

    if last.endswith(("овна", "евна", "ична", "инична")):
        return "female"
    if last.endswith(("ович", "евич", "ич")):
        return "male"
    return "unknown"


def analyze_patronyms(df: pd.DataFrame) -> Tuple[int, pd.Series]:
    """
    Определяет количество студентов без отчества и распределение студентов по полу на основе отчества.
    """
    no_patronym = df["patronim"].isna() | (df["patronim"].astype(str).str.strip() == "")
    students_without = int(no_patronym.sum())

    with_patron = df[~no_patronym].copy()
    with_patron["пол"] = with_patron["patronim"].apply(gender_identification)

    gender_counts = with_patron["пол"].value_counts()

    return students_without, gender_counts


# Задача 4
def faculty_statistics(data: pd.DataFrame) -> Tuple[pd.DataFrame, Tuple[str, int], Tuple[str, int]]:
    """
    Подсчитывает количество студентов на каждом факультете,
    а также определяет факультеты с максимальным и минимальным числом студентов.
    """
    counts = data["факультет"].value_counts()
    result = counts.to_frame(name="количество")

    max_faculty = (counts.idxmax(), int(counts.max()))
    min_faculty = (counts.idxmin(), int(counts.min()))

    return result, max_faculty, min_faculty


# Задача 5
def course_statistics(data: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Вычисляет среднее и медианное число студентов на каждом курсе.
    Возвращает две серии с результатами: сначала средние, потом медиана.
    """
    per_course = data.groupby("курс").size()

    mean_students = per_course.mean()
    median_students = per_course.median()

    return mean_students, median_students


# Задача 6
def most_popular_name(data: pd.DataFrame) -> Tuple[str, str, str, int, float]:
    """
    Определяет самое популярное имя, группу с наибольшим количеством студентов с этим именем,
    факультет, курс и долю таких студентов в общем числе.
    """
    popular_name = data["name"].value_counts().idxmax()

    subset = data[data["name"] == popular_name]
    best_group = subset.groupby("группа").size().idxmax()

    grp_row = subset[subset["группа"] == best_group].iloc[0]
    faculty = grp_row["факультет"]
    course = grp_row["курс"]

    ratio = round(len(subset) / len(data), 2)

    return popular_name, best_group, faculty, course, ratio


# Задача 7
def find_students_with_name_starting_P(data: pd.DataFrame) -> pd.DataFrame:
    """
    Находит студентов, чье имя встречается ровно один раз и начинается на "П".
    Выводит их ФИО, факультет и курс.
    """
    name_counts = data["name"].value_counts()
    unique_names = name_counts[name_counts == 1].index

    mask = data["name"].isin(unique_names) & data["name"].str.startswith("П")

    return data.loc[mask, ["фио", "факультет", "курс"]]


# Задача 8
def highest_avg_grade_faculty(data: pd.DataFrame) -> Tuple[str, str, int]:
    """
    Находит факультет, на котором средний балл студентов третьего курса самый высокий.
    Определяет пол, средний балл которого выше.
    Сначала возвращает факультет, затем пол, затем балл.
    """
    third = data[data["курс"] == "3-й"]
    fac_means = third.groupby("факультет")["средний_балл"].mean()
    best_faculty = fac_means.idxmax()

    fac_third = third[third["факультет"] == best_faculty].copy()
    fac_third["пол"] = fac_third["patronim"].apply(gender_identification)

    gender_means = (
        fac_third[fac_third["пол"].isin(["male", "female"])]
        .groupby("пол")["средний_балл"]
        .mean()
    )

    best_gender = gender_means.idxmax()
    best_grade = int(round(gender_means.max()))

    return best_faculty, best_gender, best_grade


# Задача 9
def find_consecutive_students(data: pd.DataFrame) -> pd.DataFrame:
    """
    Находит первых 5 студентов, которым номера были присвоены подряд.
    Выводит их ФИО, факультет, курс и номер группы.
    """
    df = data.sort_values("ису").reset_index(drop=True)
    isu = df["ису"].astype(int).to_numpy()

    cols = ["фио", "факультет", "курс", "группа"]

    for i in range(len(isu) - 4):
        window = isu[i:i + 5]
        if window[4] - window[0] == 4 and len(set(window)) == 5:
            return df.iloc[i:i + 5][cols]

    return pd.DataFrame(columns=cols)


if __name__ == "__main__":
    data = pd.read_csv("isu_fake_data.csv")

    # Разбиение ФИО на фамилию, имя, отчество
    parts = data["фио"].str.strip().str.split()
    data["surname"] = parts.str[0]
    data["name"] = parts.str[1]
    data["patronim"] = parts.str[2:].str.join(" ").replace("", None)

    # Задача 1
    num_students, num_groups, fsuir = filter_fsuir_students(data)
    print(f"Студентов на ФСУиР: {num_students}, Групп: {num_groups}")

    print()

    # Задача 2
    has_homonyms, total_homonyms, homonyms_per_course, max_homonym_group = find_homonymous_students(fsuir)
    print(f"Есть однофамильцы: {has_homonyms}, Всего: {total_homonyms}, Группа с максимумом: {max_homonym_group}")
    print(f"На каждом курсе: {homonyms_per_course}")

    print()

    # Задача 3
    students_without_patronym, gender_counts = analyze_patronyms(fsuir)
    print(f"Студентов без отчества: {students_without_patronym}")
    print("Распределение по полу:", gender_counts)

    print()

    # Задача 4
    faculty_counts, max_faculty, min_faculty = faculty_statistics(data)
    print(f"Факультет с наибольшим числом студентов: {max_faculty}")
    print(f"Факультет с наименьшим числом студентов: {min_faculty}")

    print()

    # Задача 5
    mean_students, median_students = course_statistics(data)
    print("Среднее число студентов на курсах:", mean_students)
    print("Медианное число студентов на курсах:", median_students)

    print()

    # Задача 6
    popular_name, name_group, faculty, course, name_ratio = most_popular_name(data)
    print(f"Самое популярное имя: {popular_name}, Группа: {name_group}, Факультет: {faculty}, Курс: {course}")
    print(f"Доля студентов с этим именем: {name_ratio}")

    print()

    # Задача 7
    result_7 = find_students_with_name_starting_P(data)
    print("Студенты с именем, начинающимся на П и встречающимся ровно один раз:")
    print(result_7)

    print()

    # Задача 8
    fac, best_gender, best_grade = highest_avg_grade_faculty(data)
    print(f"Факультет с высоким средним баллом 3-го курса: {fac}")
    print(f"Пол с наивысшим средним баллом: {best_gender}, Средний балл: {best_grade}")

    print()

    # Задача 9
    result_9 = find_consecutive_students(data)
    print("Первые 5 студентов с подряд идущими табельными номерами:")
    print(result_9)
