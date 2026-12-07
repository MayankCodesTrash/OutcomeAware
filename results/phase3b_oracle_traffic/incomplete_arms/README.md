# Incomplete arms — excluded from all aggregate statistics

The optional k8 extension of the reference-traffic diagnostic was launched but
stopped at the task's 15-minute runtime cap after **1 of 20 arms** completed.

That single arm is preserved here for transparency. It is **not** included in
any reported statistic, in the 30-arm reference-traffic total, or in the
390-arm package total, because one arm of a planned twenty cannot support any
comparison and selecting on it would be selecting on availability.

The completed and analysed reference-traffic results are the 30 k6 arms in
`../runs/`, covering 3 starts × 5 seeds × 2 budgets.
