import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import Counter
import os


# =========================================================
# LOAD DATA
# =========================================================

def read_data():

    filename = "rul_hrs.csv"

    if not os.path.isfile(filename):
        print("File not found in:", os.getcwd())
        return None

    data = pd.read_csv(filename)

    # use only first 10,000 rows as required
    data = data.head(10000)

    # remove NaN issues
    data = data.fillna(0)

    return data


# =========================================================
# CREATE RUL HEALTH GROUPS
# =========================================================

def create_health_labels(data):

    rul_values = data["rul"]

    q10 = rul_values.quantile(0.10)
    q40 = rul_values.quantile(0.40)
    q90 = rul_values.quantile(0.90)

    labels = []

    for r in rul_values:

        if r < q10:
            labels.append("Extremely Low")

        elif r < q40:
            labels.append("Moderately Low")

        elif r < q90:
            labels.append("Moderately High")

        else:
            labels.append("Extremely High")

    data["health_category"] = labels

    return data


# =========================================================
# TASK 1 : SIGNAL SEGMENTATION (DIVIDE & CONQUER)
# =========================================================

def split_signal(signal, left, right, var_limit, min_length=50):

    portion = signal[left:right]

    if len(portion) <= min_length or np.var(portion) < var_limit:
        return [(left, right)]

    midpoint = (left + right) // 2

    segA = split_signal(signal, left, midpoint, var_limit, min_length)
    segB = split_signal(signal, midpoint, right, var_limit, min_length)

    return segA + segB


def display_segments(signal, seg_list, sensor):

    plt.figure(figsize=(10,4))
    plt.plot(signal)

    for a,b in seg_list:
        plt.axvline(a, linestyle="--", alpha=0.4)

    plt.title("Segmentation Result: " + sensor)
    plt.xlabel("Time")
    plt.ylabel("Sensor Value")

    plt.show()


# =========================================================
# TASK 2 : RECURSIVE CLUSTERING
# =========================================================

def distance(p1, p2):
    return np.sqrt(np.sum((p1 - p2) ** 2))


def split_clusters(dataset, ids, k):

    if k == 1 or len(ids) <= 1:
        return [ids]

    anchor = ids[0]

    # find point farthest from anchor
    farthest = ids[0]
    max_dist = -1

    for idx in ids:

        dist_val = distance(dataset[anchor], dataset[idx])

        if dist_val > max_dist:
            max_dist = dist_val
            farthest = idx

    clusterA = []
    clusterB = []

    for i in ids:

        dA = distance(dataset[i], dataset[anchor])
        dB = distance(dataset[i], dataset[farthest])

        if dA <= dB:
            clusterA.append(i)
        else:
            clusterB.append(i)

    return split_clusters(dataset, clusterA, k//2) + split_clusters(dataset, clusterB, k - k//2)


# =========================================================
# TASK 3 : KADANE MAXIMUM SUBARRAY
# =========================================================

def kadane_algorithm(arr):

    best_sum = -float("inf")
    running_sum = 0

    start = 0
    best_left = 0
    best_right = 0

    for i in range(len(arr)):

        running_sum += arr[i]

        if running_sum > best_sum:
            best_sum = running_sum
            best_left = start
            best_right = i

        if running_sum < 0:
            running_sum = 0
            start = i + 1

    return best_left, best_right, best_sum


# =========================================================
# SIMPLE TESTS FOR ALGORITHMS
# =========================================================

def run_small_tests():

    print("\nAlgorithm Verification")

    test = [-2,1,-3,4,-1,2,1,-5,4]

    l,r,val = kadane_algorithm(test)

    print("Kadane expected = 6 , result =", val)

    step_signal = np.array([1,1,1,1,10,10,10,10])

    segs = split_signal(step_signal,0,8,1,2)

    print("Segmentation segments =", len(segs))


# =========================================================
# MAIN PROGRAM
# =========================================================

def main():

    df = read_data()

    if df is None:
        return

    df = create_health_labels(df)

    run_small_tests()

    sensor_columns = []

    for col in df.columns:
        if col.startswith("sensor_"):
            sensor_columns.append(col)

    # -------------------------------------------------
    # TASK 1 : SEGMENTATION
    # -------------------------------------------------

    print("\nTask 1 : Segmentation Analysis")

    chosen_sensors = random.sample(sensor_columns,10)

    complexity_list = []

    for sensor in chosen_sensors:

        threshold = np.var(df[sensor]) * 0.2

        segments = split_signal(df[sensor].values,0,len(df),threshold)

        score = len(segments)

        complexity_list.append((sensor,score))

        print(sensor,"segments =",score)

        display_segments(df[sensor].values,segments,sensor)

    complexity_list.sort(key=lambda x: x[1],reverse=True)

    print("\nSensors with highest segmentation complexity:")

    for s,c in complexity_list:
        print(s,c)


    # -------------------------------------------------
    # TASK 2 : CLUSTERING
    # -------------------------------------------------

    print("\nTask 2 : Recursive Clustering")

    matrix = df[sensor_columns].values

    clusters = split_clusters(matrix,list(range(len(df))),4)

    for idx,cl in enumerate(clusters):

        if len(cl) == 0:
            continue

        group_labels = df.iloc[cl]["health_category"]

        most_common = Counter(group_labels).most_common(1)[0]

        print("Cluster",idx+1,
              "size =",len(cl),
              "| majority =",most_common[0],
              "| count =",most_common[1])


    # -------------------------------------------------
    # TASK 3 : SENSOR DEVIATION (KADANE)
    # -------------------------------------------------

    print("\nTask 3 : Sensor Deviation Detection")

    sensor_scores = []

    for sensor in sensor_columns:

        change = np.abs(np.diff(df[sensor].values))

        normalized = change - np.mean(change)

        L,R,value = kadane_algorithm(normalized)

        labels = df["health_category"].iloc[L:R+1]

        print("\nSensor:",sensor)
        print("Interval:",L,"to",R)
        print("Score:",value)
        print("Label distribution:",Counter(labels))

        sensor_scores.append((sensor,value))

    sensor_scores.sort(key=lambda x:x[1],reverse=True)

    print("\nTop 3 strongest deviation sensors")

    for i in range(3):
        print(i+1,"-",sensor_scores[i][0],"score =",round(sensor_scores[i][1],2))


if __name__ == "__main__":
    main()

