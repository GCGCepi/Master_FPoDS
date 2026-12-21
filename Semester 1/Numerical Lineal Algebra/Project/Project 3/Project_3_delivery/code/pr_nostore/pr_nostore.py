"""
Tag: pr_nostore
Ex 2. PageRank vector of M_m = (1 - m) A + m S with the power method, without storing matrices
(only the lists L_j of pages that link to each page j and the out-degrees n_j).

Data: p2p-Gnutella30.mtx (link matrix G, SuiteSparse Matrix Collection), in this folder.

Run:  python pr_nostore.py
Writes results.txt in this folder.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder
