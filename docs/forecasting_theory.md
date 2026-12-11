# A cellular sheaf for grouped forecasts

Suppose A and B are bottom series and D is their total. Their independent
forecasts can be any three real numbers. Coherence requires
$x_A+x_B-x_D=0$. In a grouped hierarchy, any one bottom series can appear in
several sums. A product-store pair can contribute to a store total and a
product total simultaneously.

## Stalks and restrictions

For relation $r$, let $I_r$ be its bottom series, $k_r=|I_r|$, and $p(r)$ its
aggregate series. Make a bipartite graph with one vertex for every series and
one for every relation. Join a relation to each of its bottom series and to
its aggregate. The graph is a one-dimensional cell complex.

| Cell | Stalk | Restriction to an incident edge |
| --- | --- | --- |
| Series vertex $i$ | $\mathbb R$ | Identity |
| Relation vertex $r$ | $\mathbb R^{k_r}$ | Select the corresponding coordinate on a child edge. Sum the coordinates on the aggregate edge. |
| Incidence edge | $\mathbb R$ | Edge comparison space |

A stalk is the space of data associated with a cell. For a relation, the
stalk coordinates are local copies of the child forecasts. A restriction map
sends data from a vertex stalk into the edge comparison space. On this graph
the only strict cell incidences are from a vertex to an edge. Together with
identity maps these linear maps define a cellular sheaf on the graph. See
[Hansen and Ghrist, Definition 2.1 and `2.2](https://doi.org/10.1007/s41468-019-00038-7).

The 0-cochain space is the direct sum of vertex stalks. A 0-cochain stores
the reported forecasts $x$ and the local copies $z=(z_r)_r$. The 1-cochain
space is the direct sum of scalar edge stalks. Orient each edge to take the
series restriction minus the relation restriction. The resulting sparse
coboundary $\delta$ has rows

$$
(\delta(x,z))_{r,i}=x_i-z_{r,i},\qquad
(\delta(x,z))_{r,p(r)}=x_{p(r)}-\mathbf 1^\top z_r .
$$

For A, B and D the coordinates are $(x_A,x_B,x_D,z_A,z_B)$ and

$$
\delta=
\begin{bmatrix}
1&0&0&-1&0\\
0&1&0&0&-1\\
0&0&1&-1&-1
\end{bmatrix}.
$$

The cellular sheaf Laplacian on 0-cochains is $L=\delta^\top\delta$ with
Euclidean stalk inner products. The implementation applies $L$ by sparse
products with $\delta$ and $\delta^\top$. A product formed explicitly could
be dense within the stalk of a relation with many children.

## Global sections and exact reconciliation

Every global section lies in $\ker\delta$. The child equations force
$z_{r,i}=x_i$. The aggregate equation then forces
$x_{p(r)}=\sum_{i\in I_r}x_i$. Conversely, any coherent $x$ gives a unique
global section by copying its child values into each relation stalk.

Let $A$ be the binary matrix indicating which bottom series occur in each
aggregate. With bottom series listed first, define the summing matrix
$S=\begin{bmatrix}I\\A\end{bmatrix}$ and the raw constraint matrix
$C=\begin{bmatrix}A&-I\end{bmatrix}$. Then $CS=0$ and
$\operatorname{im} S=\ker C$. Each aggregate has a distinct series
coordinate, including when two groups contain the same children. The
forecast residual $Cx$ is derived from the incidence equations above.

For base forecasts $y$ and positive definite precision $W$, exact
reconciliation solves

$$
\min_b\ (Sb-y)^\top W(Sb-y).
$$

Under $W=I$ this is OLS. Diagonal $W$ gives WLS. With
$W=\widehat\Sigma^{-1}$ for an estimate of the base forecast error
covariance, this is the usual MinT projection. Thus, at fixed forecasts,
constraints and precision, the sheaf and standard formulations have
identical exact solutions. See [Wickramasuriya, Athanasopoulos, and Hyndman, `2 and Appendix A](https://robjhyndman.com/papers/MinT.pdf).

## Soft reconciliation

The full objective can include a finite penalty

$$
\min_{x,z}\ (x-y)^\top W(x-y)+\lambda\|\delta(x,z)\|_2^2 .
$$

For one relation the local restrictions of $z_r$ trace out the hyperplane
$\{(z_1,\ldots,z_{k_r},\sum_i z_i)\}$. The squared Euclidean distance from the
reported incident values to that hyperplane equals
$(C x)_r^2/(k_r+1)$, since the normal vector $(1,\ldots,1,-1)$ has squared norm
$k_r+1$. Eliminating all $z_r$ therefore gives

$$
\min_x\ (x-y)^\top W(x-y)+\lambda\|R x\|_2^2,\qquad
R=\operatorname{diag}\big((k_r+1)^{-1/2}\big)C.
$$

$R^\top R$ is the reduced quadratic penalty, obtained by minimizing over
the relation coordinates. Different relation graphs or stalk inner products
can produce different soft penalties for the same exact coherent subspace.
The normalization here follows from the chosen incidence metric.

With $y=(10,14,30)$ and unit precision, the exact result is $(12,16,28)$.
At $\lambda=1$, the soft result is $(11,15,29)$. The raw constraint gap is
$-6$ before reconciliation, $-3$ after the soft fit, and $0$ after the
exact fit.

In the outage comparison, each aggregate variable $x_i$ appears in one
sum constraint. For fixed bottom forecasts $b$, its terms are
$w_i(x_i-y_i)^2+t_i(x_i-(Sb)_i)^2$, where $t_i$ includes the penalty
strength and row scaling. Its minimizing value and the resulting bottom
fit term are

$$
x_i=\frac{w_i y_i+t_i(Sb)_i}{w_i+t_i},\qquad
\frac{w_i t_i}{w_i+t_i}\big((Sb)_i-y_i\big)^2.
$$

The runner uses this smaller weighted fit when every missing bottom is
the sole unknown in at least one observed sum. Those observed sums and
the observed bottom rows give the reduced problem a unique minimizer.
When this check fails, the stacked solve uses the same scaled
minimum-norm convention for all soft penalty variants.

## Solving and missing forecasts

The sparse least-squares solves use column-scaled LSMR. For MinT, the
calibration sample covariance is shrunk toward its diagonal with fixed
configurable strength $\gamma$. A variance floor keeps the diagonal positive.
Write the estimate as $\widehat\Sigma=D+UU^\top$. The solver uses the identity

$$
r^\top(D+UU^\top)^{-1}r
=\min_q\ \|D^{-1/2}(r-Uq)\|_2^2+\|q\|_2^2,\qquad r=Sb-y .
$$

This uses the thin calibration factor and avoids storing a dense series by
series covariance. Pass `nonnegative=True` to `mint_reconcile` to impose
$b\geq 0$ in the augmented solve. The auxiliary variables $q$ can take either
sign and keep their quadratic penalty. Returning $Sb$ makes every aggregate
the sum of nonnegative bottom forecasts. With diagonal covariance, this
reduces to bounded weighted least squares.

For missing forecasts, the data fit uses observed rows only. In MinT this
uses the corresponding principal submatrix of $\widehat\Sigma$. A horizon
with at least one positive-precision observation can still leave some
forecasts underdetermined. For unconstrained reconciliation, LSMR selects
a minimum-norm solution in scaled coordinates. A bounded fit can also have
multiple minimizers. The benchmark masks intermediate forecasts and keeps
the inputs required by bottom-up and top-down.
