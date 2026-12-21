"""
Tag: pr_power
Ex 1. PageRank vector of M_m = (1 - m) A + m S with the power method, using sparse matrices.

Data: p2p-Gnutella30.mtx (link matrix G, SuiteSparse Matrix Collection), in this folder.

Run:  python pr_power.py
Writes results.txt in this folder.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder
