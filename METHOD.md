# Bounding a Wilson transfer gap on open SU(2) patches

**Computational note • 23 December 2026 • Version 1.0**

This note specifies the argument implemented by the replay package. It is an unreviewed derivation with executable checks. The word *certificate* refers to a finite witness checked under the assumptions and mathematical identities below. The checker does not formalize the mathematics in a proof assistant. No infinite-volume or continuum limit is taken.

## 1. Observable and normalization

Take a connected open rectangular square lattice with $m$ elementary faces, $E$ links, no matter and no external charges. Average over gauge transformations at **all** vertices, including the boundary. Each oriented link carries normalized SU(2) Haar measure. A reversed traversal uses the inverse element. Write $\tau(g)=\mathrm{Tr}(g)/2$ in the defining representation and

$$
Z(x)=\int e^{x\tau(g)}\,dg,\quad f_x(g)=e^{x\tau(g)}/Z(x),\quad
G_s(U)=\prod_{p=1}^m f_s(U_p).
$$

$U_p$ is the ordered product around a face. We also use $G_s$ for the multiplication operator and $M=G_s^{1/2}$. Let $D$ be the restriction to gauge invariants of the product of link convolutions with $f_t$, $t>0$. The convolution commutes with gauge transformations. On the physical subspace the Euclidean one-step Wilson transfer operator, up to an overall positive scalar, is

$$
T=MDM,\quad A=D^{1/2}G_sD^{1/2}.
$$

These positive operators have identical nonzero eigenvalues since they are the two products of $MD^{1/2}$ and its adjoint. Multiplying all transfer weights by a common positive constant changes neither the ratio nor the lattice gap

$$
\Delta=-\log(\lambda_1/\lambda_0),\qquad \lambda_0\ge\lambda_1\ge\cdots .
$$

Time spacing is one. The tabulated isotropic runs use $t=s=\beta$. These are finite patches in two spatial dimensions with discrete Euclidean time. They do not identify the first excitation as a particular particle. See [Lüscher (1977)](https://doi.org/10.1007/BF01614090) for the transfer-matrix setting.

At finite size the continuous kernel of $T$ is strictly positive on a compact configuration space. A real top eigenfunction cannot change sign on sets of positive measure, since replacing it by its absolute value would then strictly improve its Rayleigh quotient. The positive kernel maps a nonzero nonnegative eigenfunction to a strictly positive function. Orthogonality therefore rules out a second top eigenfunction. The gauge action preserves the positive top eigenfunction by uniqueness and normalization. This already gives qualitative positivity of the physical gap. The computational goal is a **numerical enclosure of a specified width**.

## 2. Which states are omitted?

Write $n=2j$, $d_n=n+1$ for the representation dimension, $\chi_n$ for its character, and $a\otimes b=\{|a-b|,|a-b|+2,\ldots,a+b\}$ for the fusion set. By the SU(2) class measure $(2/\pi)\sin^2\theta\,d\theta$, $\tau=\cos\theta$ and $\chi_n=\sin((n+1)\theta)/\sin\theta$,

$$
f_x=\sum_{n\ge0}(n+1)k_n(x)\chi_n,\quad
k_n(x)=\frac{I_{n+1}(x)}{I_1(x)}=\frac{z_n(x)}{z_0(x)},\quad Z(x)=z_0(x),
$$

$$
z_n(x)=\sum_{q\ge0}\frac{(x/2)^{2q+n}}{q!\,(q+n+1)!}.
$$

The limits at zero are used. The series follows from the Fourier expansion of $e^{x\cos\theta}$ and the Bessel recurrence, or by direct integration of powers. See [DLMF 10.25](https://dlmf.nist.gov/10.25) and [10.35](https://dlmf.nist.gov/10.35). Because convolution averages unitaries, $0<k_n(t)\le1$. Comparing individual nonnegative series terms gives $k_n(t)\le(t/2)^n/(n+1)!$.

Peter-Weyl decomposition and gauge averaging give an orthonormal basis of spin networks. A two-valent vertex requires identical spins. Three incident spins must fuse to zero, with multiplicity one. At degree four the multiplicity is $|(a\otimes b)\cap(c\otimes d)|$. The implementation separates a four-valent vertex into two trivalent vertices with an auxiliary edge. Fixing that edge to the identity gives the original graph. Conversely any group value on the new edge can be gauged to identity, with Haar measure preserved on the remaining edges. Thus this is a change of basis. The auxiliary edge contributes **no temporal multiplier**. Its spin is bounded by the sum of two physical edge labels. See [Burgio et al. on the physical Hilbert space](https://arxiv.org/abs/hep-lat/9906036) and [plaquette matrix elements](https://arxiv.org/abs/hep-lat/9911019).

On a basis label $\ell$, $D$ is diagonal with $d(\ell)=\prod_{e\in E} k_{\ell_e}(t)$. Let $P$ retain every label whose computed upper bound is at least $\delta=10^{-e}$, including possible equality. The factorial majorant eventually decreases, so all large link labels can be discarded together. A partial product below threshold cannot grow as more links are assigned. The sweep in **count.py** groups physical edge histograms and counts intertwiners directly. It checks threshold separation on the final retained histograms independently of explicit label generation. Both methods use **bounds.py** for the Bessel intervals. The tail obeys

$$
0 \le (I-P)D(I-P)\le \delta I,\qquad
B=\|G_s\|\le(e^s/Z(s))^m,\qquad b=\delta B .
$$

The baseline applies the min-max principle to $T$ and $MPDPM$. For each index $i$, $0\le\lambda_i(T)-\lambda_i(PAP)\le b$. The use of $T$ for this comparison is deliberate. A direct norm bound on $A-PAP$ would have cross terms.

## 3. Integrating the spatial weights before spectral truncation

The checker computes the two finite matrices

$$
F=PAP,\qquad H=P D^{1/2}G_s^2D^{1/2}P,\quad
G_s^2=\left(\frac{Z(2s)}{Z(s)^2}\right)^mG_{2s}.
$$

It does **not** replace $PG_s^2P$ by $(PG_sP)^2$. Their difference measures coupling to the omitted subspace. A character insertion on a face fuses its label $n$ with every traversed link. On a link belonging to just one face, $n$ must lie in $a\otimes A$ for initial and final labels $a,A$. If two faces $i,j$ touch the link, there must be some $x\in(a\otimes n_i)\cap(A\otimes n_j)$, so $n_i\le a+A+n_j$. Every face in an open patch has a finite path to the exterior in the dual graph. Propagating this inequality yields a finite exact character sum for **each** matrix element, including an interior face. Intermediate fusion labels are not clipped to $P$.

### 3.1 Local tensors and signs

Indices $i=0,\ldots,a$ denote magnetic number $a/2-i$. Use real Condon-Shortley coefficients $C(a,i,b,j;c)$ with output index $i+j-(a+b-c)/2$. The exact factorial sum matches [DLMF 34.1](https://dlmf.nist.gov/34.1) and [34.2](https://dlmf.nist.gov/34.2). In the planar implementation use normalized edge tensors $\sqrt{a+1}D^{a/2}(U)J_a$ with $(J_a)_{i,a-i}=(-1)^i$ and cyclically ordered $3j$ tensors at vertices. A two-valent vertex is a triple with one zero spin. The group integral couples an old edge and a character edge to the new edge via a CG coefficient at each endpoint and a factor $\sqrt{(a+1)/(A+1)}$.

At a face corner the incoming and outgoing edge labels change from $a,b$ to $A,B$, while the spectator is $q$. By equivariance the contraction on the spectator is scalar. Its trace is the highest-weight diagonal times $q+1$. That dimension cancels the two $3j$ normalizations. With $j$ the second magnetic offset, $i=(a+b-q)/2-j$, $I=i+h-(a+n-A)/2$, $J=j+n-h-(b+n-B)/2$, the corner factor is

$$
\sum_{j,h}(-1)^h C(a,i,b,j;q) C(A,I,B,J;q)
 C(a,i,n,h;A) C(b,j,n,n-h;B).
$$

Out-of-range indices contribute zero. Cyclically rotating a $3j$ tensor leaves it unchanged. The old and new $3j$ phases around an entire clockwise face multiply to $+1$ because the horizontal differences telescope and $\sum q$ around the cycle is even by fusion parity. A reversed edge contributes $(-1)^n$ from $(D(g^{-1})J)=(-1)^n(D(g)J)^T$. Closing the normalized edges with $J^{-1}$ instead of $J$ supplies $(-1)^n$ per corner. The residual face phase is therefore $(-1)^{n N_{\rm forward}}$, including any auxiliary links. These conventions determine **planar.py**.

### 3.2 Independent strip layout

For one-row strips, both horizontal rails run to the right, the rungs point down, and the original edge variable is $\sqrt{a+1}D^{a/2}(U)$ without $J$. A top vertex with left, right and vertical labels $l,r,c$ carries $C(r,v,c,w;l)/\sqrt{l+1}$. At the bottom use $C(l,u,c,w;r)/\sqrt{r+1}$. On a clockwise loop, the top rail and right rung follow their orientations, while the other two links are reversed. On a reversed link use the complementary index $n-h$ and distribute its sign $(-1)^h$ to each endpoint. The upper left contraction is exactly the preceding corner sum. For the upper right, fix the right spectator index to zero, write $v=w-(q+c-a)/2$, and use

$$
\frac{q+1}{\sqrt{(a+1)(A+1)}}
\sum_{w,h} C(q,0,c,w;a) C(q,0,C,W;A)
 C(a,v,n,h;A) C(c,w,n,h;C),
$$

where $W=w+h-(c+n-C)/2$ and $C$ in the third spin slot denotes the new rung label. The lower left is the reflected upper right. The lower right is the reflected upper left times $(-1)^n$. Each edge dimension ratio is included once. Summing the common intermediate rung from left to right gives **recouple.py** and **gram.py**. The strip and planar conventions can differ by a fixed sign on each basis vector. The tests require a consistent choice of sign across the entire small matrix.

The exact local scalar $x$ is stored as $x|x|$ in rational arithmetic. Products then commute with this encoding. For addition the cross term is computed by an integer square root with a perfect-square check. If that test fails, calculation stops. Signed roots of the final rational squares are enclosed by integer floor and ceiling operations.

## 4. A sharper a posteriori bound

The goal is control of two ordered eigenvalues without assuming isolated excited states. Split the full electric space into $P$ and $Q_0=I-P$. For any retained vector $v$ let $D_S=PDP$ restricted to the retained space. Then

$$
L(v)=v^*Hv-\sum_{\ell\in S}\frac{|(Fv)_\ell|^2}{d(\ell)}
=\|Q_0G_sD^{1/2}v\|^2,\qquad
\|Q_0Av\|^2\le\delta L(v).
$$

The equality uses the full second moment, so no approximation to the omitted vectors appears. It is valid even for vectors that are poor eigenvector guesses. This is the step that replaces a global worst-case loss by a direction-dependent estimate.

### 4.1 Checking tentative vectors

The generator proposes nonincreasing nonnegative numbers $\theta_j$ and real vectors $v_j$. Let $V_k=[v_0,\ldots,v_{k-1}]$, $\Theta_k=\mathrm{diag}(\theta_j)$, $P_k$ the orthogonal projection onto their span, and $r$ the number of supplied columns. The verifier computes upper bounds

$$
g_k\ge\|V_k^*V_k-I\|,\quad R_k\ge\|FV_k-V_k\Theta_k\|_F,\quad f\ge\|F\|_F .
$$

For the first norm it uses maximum absolute row sum on the symmetric Gram error. It requires $g_k<1/4$. On the span of $V_k$ the quadratic-form error between $F$ and $V_k\Theta_k V_k^*$ is at most

$$
E_k=f g_k+(1+g_k)R_k .
$$

Indeed, insert $F V_k V_k^*$ between them. On this span $\|I-V_kV_k^*\|\le g_k$ and $\|V_k\|\le\sqrt{1+g_k}\le1+g_k$. The finite cross block has norm $\|(P-P_k)FP_k\|\le h_k=R_k/(1-g_k)$, by the smallest singular value bound on $V_k$. For the finite complement of the largest witness block use

$$
u_r^2\ge f^2-\frac{\sum_{j<r}\|Fv_j\|^2}{1+g_r}
\ge \|(P-P_r)F(P-P_r)\|^2.
$$

This follows by decomposing the Frobenius norm into columns along $P_r$ and its orthogonal complement. The code uses lower bounds for the subtracted norms. All inequalities here and below are rounded outward.

### 4.2 Ordering the spectrum by min-max

For $i=0,1$, the span of the first $i+1$ vectors proves the lower bound $\theta_i(1-g_{i+1})-E_{i+1}$ on $\lambda_i(F)$ and hence on $\lambda_i(A)$. Restrict the upper-bound calculation to vectors perpendicular to the first $i$ proposals. For $i<k\le r$, decompose this restricted space into the part of $P_k$ perpendicular to those proposals, the retained complement of $P_k$, and $Q_0$. Write

$$
a=\theta_i(1+g_k)+E_k,\qquad
c=\begin{cases}u_r & k=r,\\
\max\{\theta_k(1+g_r)+E_r,u_r\}+h_r & k<r.\end{cases}
$$

To justify $c$, decompose the retained complement of $P_k$ into its part inside $P_r$ and its part perpendicular to $P_r$. For the former, $V_r^*x$ has its first $k$ entries zero. The cross term costs at most $h_r$ in operator norm. The same argument with $i$ in place of $k$ supplies the finite upper bound used by the baseline.

The three diagonal block norms are bounded by $a,c,b$. The first finite cross norm is at most $h=h_k$. The retained-complement to tail norm is at most $\sqrt{cb}$ by positivity of $A$. For a unit vector $x$ in the first block, replace $x$ by $V_kV_k^*x$ with error at most $g_k$. Only the coefficients numbered $i$ through $k-1$ survive. Cauchy-Schwarz and positivity give a bound on the remaining cross norm

$$
w=\sqrt{\delta(1+g_k)\sum_{j=i}^{k-1}L(v_j)}+g_k\sqrt{bf}.
$$

Thus the largest Rayleigh quotient on the restricted space is at most the largest eigenvalue of

$$
\begin{pmatrix}a&h&w\\h&c&\sqrt{cb}\\w&\sqrt{cb}&b\end{pmatrix}.
$$

If $a>c+b$, the lower $2\times2$ block has norm $c+b<a$. The resolvent of that block decreases for shifts above its norm. Evaluating the Schur complement at $a$ rather than the unknown largest eigenvalue gives the valid upper bound

$$
a+\frac{h^2(a-b)+2hw\sqrt{cb}+w^2(a-c)}{a(a-c-b)}.
$$

In **spectral.py** the square root in the numerator is rounded up. The denominator uses the exact symbolic cancellation $cb-(\sqrt{cb})^2=0$. If the separation condition fails the checker skips this candidate. It takes the minimum over valid $k$ and the baseline, separately for each eigenvalue. No separation between approximate states within the first block is required.

For intervals $[\ell_i,u_i]$ the ratio is in $[\ell_1/u_0,u_1/\ell_0]$. The checker declines to print a positive full-gap interval unless this whole bound lies in $(0,1)$. A failed test is a limitation of the bound, not a demonstration of a gapless system.

## 5. Rounding, resources and scope

**bounds.py** represents endpoints as integer multiples of $10^{-40}$. Positive series are enclosed by the accumulated sum and a geometric majorant on the remainder using a decreasing term ratio below one. Logarithms use powers of two to reduce the argument to $[1,2]$, then the positive series for $2\operatorname{atanh}((x-1)/(x+1))$ with geometric tail. Matrix entry intervals become integer midpoints with uniform upper radii $\epsilon_F,\epsilon_H$. For a vector $v$ the component error is bounded by $\epsilon_F\|v\|_1$ and the quadratic-form error by $\epsilon_H\|v\|_1^2$. The matrix Frobenius error is at most $N\epsilon_F$, with $N$ the retained dimension. Vector guesses have denominator $10^{17}$. Decimal endpoints are rounded outward once more at display time. The bound on a squared norm never squares a negative lower bound.

The dense generator uses a binary64 eigensolver only to propose witnesses. Replay forms the lower triangle of the two matrices once. **streaming.py** accumulates the Frobenius sum, $Fv_j$, $v_j^*Hv_j$ and both entry radii. This uses $O(Nr+r^2)$ accumulator storage plus basis, recursion and angular caches, with quadratic pair enumeration. The dense alternative checks the same moments by direct matrix products. The verifier and generator share the group algebra and bounds code. Agreement between them is not an independent derivation of the mathematics.

Tests therefore use a second CG construction by spin lowering, direct integration of Haar polynomials, a two-face projector formula, two graph layouts, a separate multiplicity sweep and exact rational inertia tests for the spectral inequalities. These tests cover finite instances. They cannot rule out errors in general representation conventions, dimension-dependent logic or the proof above. A separate mathematical review remains necessary.
