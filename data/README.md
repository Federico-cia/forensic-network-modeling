# Data and provenance

The study uses the 84 by 84 Infinito matrix released with Legramanti, Rigon, Durante and Dunson (2022). The download is pinned to Git revision 7310c81774ee8428ba94a68b069f1f0e60f99b95 and validated against SHA-256 a32ba7ae1d15d6073f6ed75a94137f15bed35de78b3a44c82c8a37b303016f61 before parsing in Python. Run any profile once, or run the acquisition command from the repository root. [Paper](https://doi.org/10.1214/21-AOAS1595) · [Replication repository](https://github.com/danieledurante/ESBM) · [Upstream preprocessing](https://github.com/danieledurante/ESBM/blob/7310c81774ee8428ba94a68b069f1f0e60f99b95/Application/application.md)

    python -c "from src.data import read_infinito; read_infinito()"

The upstream authors began with 156 roster entries and 47 monitored meetings in a 2007–2009 Italian investigation. They corrected several reported participation omissions, filtered the roster and selected the five largest documented locali. This project analyzes the entire resulting within-roster square and retains the authors' binary projection. The upstream archive uses the RData format. The Python rdata parser reads it directly. The archive also contains the original study's rectangular cross-roster evaluation array. Its rows refer to people outside this paper's target roster.

| Field | Role in this study |
| --- | --- |
| Y | Binary symmetric graph. A 1 means at least one monitored co-attendance. A recorded 0 means no co-attendance appears in the release. Diagonal entries are excluded. |
| Role | Judicial coding distinguishes 17 recorded leaders and 67 other recorded affiliates. The role-informed fits use the count of coded leaders at a dyad's endpoints. |
| Locale | Five document-coded locality groups with sizes 16, 14, 23, 15 and 16. Used for descriptive homophily and an external partition agreement benchmark. |
| Validation and test mask | Randomly selected unordered roster pairs. Both symmetric matrix cells become missing. True labels remain outside estimators. |

The topology is a projection of meetings. It loses event times, counts and attendance structure. A surveillance omission and a true absence can both be recorded as zero. The judicial attributes share institutional provenance with the network and can share ascertainment biases. The replication release uses anonymous node numbers. The repository excludes the raw file and checkpoints containing row-wise latent draws. Figures and tables carry no names or published rankings of individuals.

## Candidate assessment

| Release | Quality and relevance | Attributes and external labels | Scale and feasibility | Access and rights |
| --- | --- | --- | --- | --- |
| **Infinito** | Peer-reviewed replication. Co-attendance supports reconstruction and block validation in an organized-crime setting. Case-file ascertainment and projection affect interpretation. | Judicially coded role and locale. Locale can be held out as an external benchmark. | 84 nodes and 663 symmetric ties in the published analytic graph. The original size is feasible for every family. | Public checksum-pinned author repository with an MIT LICENSE. A separate data-specific license for the underlying UCINET/judicial material was not located. Raw data is fetched on demand. |
| **Montagna** | Peer-reviewed, documented surveillance data on meetings and calls, with links to procurement investigation. Separate measurement channels allow triangulation where nodes overlap. | Roles and judicial-process codes are available. No equivalent verified locale partition comes with the edge-list schema. | Meetings 101/256 nodes/edges, calls 100/124. Both are feasible. | Public DOI record and CC BY 4.0. |
| **Elliptic** | Original AML benchmark with labeled Bitcoin transactions. Opaque labels and features derived from nonpublic sources or neighbors limit some interpretations. | 166 features and partial transaction-status labels. Status is a classification target, without an independent actor-community reference. | 203,769 nodes and 234,355 directed payment edges across temporal snapshots. A common dense-dyad analysis would require a substantial redesign. | Kaggle release. Independent documentation reports CC BY-NC-ND 4.0, which restricts commercial reuse and sharing adaptations. |
| **ICIJ Offshore Leaks** | Investigative source relevant to corporate ownership and intermediaries. Multiple leaks and jurisdictions have different coverage. An appearance has many explanations. | Multiple node types, source jurisdiction and roles with varying completeness. No common external illicit-membership label. | Hundreds of thousands of records in a heterogeneous graph. A directed or multipartite design would be necessary. | ODbL database and CC BY-SA contents as described by ICIJ. |

[Montagna data and license](https://zenodo.org/records/3938818) · [Montagna study](https://doi.org/10.1371/journal.pone.0236476) · [Original Elliptic paper](https://arxiv.org/abs/1908.02591) · [Elliptic license documentation](https://github.com/nesfit/DeanonymizedEllipticBitcoinDataset) · [Elliptic release](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) · [ICIJ documentation and terms](https://offshoreleaks.icij.org/pages/database)

