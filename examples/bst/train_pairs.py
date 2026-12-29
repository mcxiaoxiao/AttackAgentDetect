"""Fit both controls on synthetic training data. Run after installing the package."""
from attackagent import BSTPairScorer, BSTTrace

traces = [
    BSTTrace(("ls", "cat", "pwd", "ls") * 3),
    BSTTrace(("ls", "pwd", "cat", "ls") * 3),
    BSTTrace(("curl", "wget", "curl", "wget") * 3),
    BSTTrace(("grep", "find", "cat", "grep") * 3),
]
pairs = [(0, 1), (1, 0), (0, 2), (0, 3), (1, 2), (2, 3)]
labels = [1, 1, 0, 0, 0, 0]
for configuration in ("two", "six", "full"):
    scorer = BSTPairScorer(configuration=configuration).fit(traces, pairs, labels)
    print(configuration, scorer.feature_names_)
    print(scorer.rank(traces[0], traces[1:]))
