# How large must the correction be?

This is a draft derivation for a single identity block in the ATG cut estimate. It explains why extreme scaling arises and supplies a family with exact reference ranks. It makes no assertion about simultaneous optimality on different tensor cuts. Independent mathematical and priority review are still needed.

## 1. Spectral lower bound

Write $I_n=Z+G+E$, with $\operatorname{rank}Z=r$, $1\le r<n$, $G\in M\mathbb Z^{n\times n}$, $M=2^q\ge2$, and $\|E\|_2\le\delta<1$. Put $a=n-r$ and $L=\|G\|_2$. There is no grid assumption on Z for this lower bound.

$$
L\ \ge\ \begin{cases}
M & a\le r,\\
M^{a/r}(1+\delta)^{-(a-r)/r} & a>r .
\end{cases}
$$

**Proof.** Since $I-E$ is nonsingular, $s=\operatorname{rank}G\ge a$. Any nonzero entry gives $L\ge M$. A nonzero minor of G of order s has magnitude at least $M^s$. The product of the s largest singular values dominates that minor, for example by Cauchy–Binet. Since $G=-Z+(I-E)$, the Eckart–Young theorem gives $\sigma_{r+1}(G)\le1+\delta$. If $a>r$, then

$$
M^s\le\prod_{i=1}^s\sigma_i(G)\le L^r(1+\delta)^{s-r}.
$$

The resulting bound increases with s because $M>1+\delta$. Use $s\ge a$. Also $|\|Z\|_2-L|\le 1+\delta$, and the largest absolute entry of G is at least $L/n$. A spectral bound and an entrywise bound differ by up to this factor.

**ATG's Frobenius convention.** The preceding display assumes a spectral error below 1. For a relative Frobenius budget $\|E\|_F\le\epsilon\sqrt n$, a separate estimate follows. First $s\ge (1-\epsilon^2)n-r$ by restricting E to the kernel of $I-E$. For $s>r$, the singular value inequality for a rank-r perturbation gives $\sigma_{r+j}(G)\le\sigma_j(I-E)$ for $1\le j\le s-r$. The Euclidean norm of the first $k=s-r$ singular values of $I-E$ is at most $\sqrt k+\epsilon\sqrt n$ by the triangle inequality for this unitarily invariant norm. Using the geometric mean bound,

$$
M^s\le L^r(1+\epsilon\sqrt{n/k})^k.
$$

In particular if $L\le M^\gamma$ for $\gamma\ge1$, then
$$
\frac{r}{n}\ge \frac{1-\epsilon^2-\epsilon/(q\ln 2)}{1+\gamma}.
$$
Indeed $k\log_2(1+\epsilon\sqrt{n/k})\le \epsilon n/\ln 2$. For $s\le r$ the rank bound alone is sufficient. This complements the denominator-based estimate in [ATG, Section 2](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex). A bound on correction size is an additional assumption.

## 2. A matching family for fixed dimension

Fix n and r as above. Choose an integer $g\ge 1$, $t=2^{-g}$, $q=rg$, $b=ag$. We construct a rank-r dyadic Z with denominator dividing $2^b$, correction entries divisible by $2^q$, and

$$
\|E\|_2\le\frac{t}{1-t},\qquad
\frac{\|E\|_F}{\sqrt n}\le\frac{t}{\sqrt{1-t^2}},\qquad
\|G\|_2\le\frac{2^{g\max(a,r)}}{1-t}.
$$

For $a\le r$, $\|G\|_2=2^q$ exactly. Otherwise the upper and lower bounds on $\|G\|_2$ differ by a ratio tending to 1 as g grows at fixed n and r. This proves a leading-order result along the stated dyadic sequence. It does not optimize all finite parameters.

### A binary bridge

For $h\ge d>0$ define $B(h,d)$ with h rows and d columns. If $h=d$ take the identity. If $h\ge 2d$ stack $I_d$ over $B(h-d,d)$. If $d<h<2d$ stack $I_d$ over $B(d,h-d)^T$.

The bridge is totally unimodular. Transposition and stacking identity rows preserve this property by minor expansion. Its first d rows form $I_d$. Every d consecutive rows form a basis, and the last j rows in the last j columns form a basis for every $1\le j\le d$.

Here are details of the induction for the latter two claims. When $h\ge 2d$, any crossing window between the first two identity copies is a cyclic permutation of the identity, and the suffix statements follow from the smaller bridge. When $h=d+f$ for $0<f<d$, the bottom block is $T=B(d,f)^T$. A full window taking the first j rows of T omits the first j identity rows. Its determinant up to sign is the leading j-square of T, which is an identity. For a trailing j-square with $j\le f$ use the corresponding trailing square of $B(d,f)$. For $j>f$ expand along the last $j-f$ identity rows to leave the f consecutive columns numbered $d-j+1$ through $d-j+f$ of T in one-based indexing. These correspond to consecutive f rows of the smaller bridge.

### Cyclic bases and a rank-r pattern

Write $n=kr+d$ with $0\le d<r$. Set $B=B(r,d)$, taking no columns when $d=0$. Make a matrix V with r rows and n columns. For $k=1$ take $[I_r,B]$. For $k\ge2$ take $k-1$ identity copies, followed by B and a final identity. The resulting V is totally unimodular by the same minor argument. Any r cyclically consecutive columns are a basis. A window reaching into just one end of B uses its leading or trailing square. A window containing all of B needs a consecutive d-row minor. Windows confined to repeated identities are immediate. This is related to [adjacent independent row constructions](https://arxiv.org/abs/1605.08998).

Use zero-based indices $v_i$ for the columns of V. Let $w_i$ be the unique row functional taking value 1 on $v_i$ and zero on its preceding $r-1$ cyclic columns. Set $P_{ij}=w_i v_j$. By Cramer's rule, each entry is 0 or ±1. P factors through r dimensions, and its leading r-square is unit upper triangular. Hence its rank is r.

The preceding cyclic zeros exclude $j-i>a$ and $0<i-j<r$. When $a\ge r$ and $i-j>a$, the column $v_{a+j}=v_j$ lies among the preceding $r-1$ columns because the last r columns are an identity copy. When $a<r$ and $i=r+\ell$, the first a rows of B are $I_a$. The functional $w_i$ is then exactly the coordinate row $e_\ell^T$, since it kills the appropriate identity suffix and earlier bridge columns. The only possible nonzero below that diagonal row is at column $\ell$. In all cases the nonzero off-diagonal offsets obey
$$
1\le j-i\le a\quad\text{or}\quad r\le i-j\le\max(a,r).
$$

### Apply the exponents

Set $Z_{ij}=2^{g(i-j)}P_{ij}$. This is a diagonal similarity. Set G to the negative strictly lower part of Z and E to its negative strictly upper part. The offsets give exactly the asserted divisibility and denominator restrictions. Each offset diagonal has spectral norm at most its largest entry magnitude. Summing over offsets proves the two spectral bounds. Summing squares in each row gives the Frobenius bound. If $a\le r$, G has only one nonzero offset, with norm $2^q$.

### Consequence for the scaling cost

Fix $\gamma\ge1$. For $\gamma>1$, choose rational ratios $a/r<\gamma$ approaching $\gamma$. The construction gives $\|G\|_2\le M^\gamma$ for sufficiently large g at each such ratio and relative Frobenius error tending to zero. For $\gamma=1$ use $a=r$. One can repeat blocks diagonally without changing the relative error or operator norm. Along a suitable sequence of dimensions and moduli this attains the limiting lower fraction $1/(1+\gamma)$ from Section 1. The denominator is allowed to grow with the chosen ratio. This is an existence statement along sequences with vanishing error.

## 3. A numerical check independent of order-of-growth notation

Take $n=5,r=2,g=8$, so $M=65,536$, $b=24$ and fix $\delta=0.01$. Any rank-2 solution needs $\|G\|_2\ge 16,693,953.87$ rounded to cents. The constructed matrix has spectral error approximately 0.0039063 and correction norm 16,810,143.50, within 0.70% of the lower bound. By comparison, if every correction entry has magnitude at most M, then $\|G\|_2\le5M$, which rules out rank at most 2. Two copies of the 2×2 rank-one construction with $g=16$ and a singleton attain rank 3 under that entry cap. This more restrictive correction budget changes the best achievable rank.

The 4×4 underflow example in the main note deliberately uses a different integer pattern to isolate the first scaling step. The general family supplies the larger stress cases, including the 9×9 example.
