def multiply(A, B):

    if len(A[0]) != len(B):
        raise ValueError("inner dimentions does not match")
    C = [[0.0] * len(B[0]) for _ in range(len(A))]
    for row in range(len(A)):
        for col in range(len(B[0])):
            tmp = 0
            for i in range(len(B)):
                tmp += A[row][i] * B[i][col]
            C[row][col] = tmp
    return C

def transpose(A):
    A_T = [[0.0] * len(A) for _ in range(len(A[0]))]
    for i in range(len(A)):
        for j in range(len(A[0])):
            A_T[j][i] = A[i][j]
    return A_T


def add(A, B):
    if len(A) != 1:
        raise ValueError("wrong size, expected one row")
    if len(A[0]) != len(B):
        raise ValueError("wrong bias size")
    for elem in range(len(A[0])):
        A[0][elem] += B[elem]
    return A


def relu(A):
    if len(A) != 1:
        raise ValueError("wrong size, expected one row")
    for elem in range(len(A[0])):
        A[0][elem] = max(0, A[0][elem])
    return A

def argmax(logits):
    m = max(logits)
    for el in range(len(logits)):
        if m == logits[el]:
            return el
