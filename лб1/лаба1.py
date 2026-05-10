# Функція OR
def logic_or(x1, x2):
    return 1 if (x1 or x2) else 0


# Функція AND
def logic_and(x1, x2):
    return 1 if (x1 and x2) else 0


# XOR через OR та AND
def xor_function(x1, x2):
    y1 = logic_or(x1, x2)    # OR
    y2 = logic_and(x1, x2)   # AND

    # XOR = OR AND NOT(AND)
    result = y1 and (not y2)

    return int(result)


# Перевірка таблиці істинності
print("x1 x2 | XOR")
print("------------")

for x1 in [0, 1]:
    for x2 in [0, 1]:
        print(f"{x1}  {x2}  |  {xor_function(x1, x2)}")
