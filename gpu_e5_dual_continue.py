"""Conditional selected-parent FULL shared-E5 continuation; no execution on import.

  python -B gpu_e5_dual_continue.py self-test
  python -B gpu_e5_dual_continue.py run --input-dir INPUTS --parent-run COMPLETED \
    --run-dir NEW --model-dir PINNED_PUBLIC_SNAPSHOT

Two additional epochs, fresh AdamW1e-5/500-horizon schedule. Standard pool-score
exports use kind=e5_dual_continue_gradcache; old fusion adapters need a separate
explicit adapter for this new experiment. No CSV/fusion/submission is performed.
Only runtime Python handles private numeric inputs. Never decode/print tokens,
arrays, IDs, exception strings or private text. Parent files are read-only.
The frozen core and plan are embedded with byte SHA verification for standalone
deployment. PM alone authorizes/launches jobs; preparing this source is not launch.
"""
from __future__ import annotations
import argparse, base64, copy, hashlib, json, math, os, sys, tempfile, time
import traceback, types, zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
CORE_SHA = "ae389ddf8688de681c15f519a793abdddd1b15405858186699c272bf3161c928"
PLAN_SHA = "369de5379750d5515ad9dbc9e272c5dfc079829c829504f0506ada8952e6f5b1"
CORE_B85 = "c-qB%YjfK=lIVB;3J$k+icBb4k{_|9Fg4k8a?YkElblL&X6}wk#iB$?=2{{Zl1l7&y}$kT0{{U&WIHo+Z>nOE1kiXj8r_ZVhHcxw73tTgN<3><<X_V`i3iz!n-uACkY>AmRSxoOb8D4XQIW*fn=|W|-`~Bnel4Q-r)YVVSgSNk2Gu@Gv$cP8^mDR`_M6K3bF^M>5-ZKV=F6x`^UQM6Y`NLTkj=VIiY(b!gOwE(>#wd=?6cCU09JCdgNnCFR{2M7Zg!h=nO4?M@7_)@i#6Z|4dS%0j<2bLWBLLqkZyecmKWDh)p2qb#`|b<Wa<CPWV0GnNm*HzQ{HA!bCoWwpMLw@!mduOEQf}dRkYcZ$8r8G+vHJv97k1TMayMUmac#FG0!Utl1i&cwt0n3PnLV^sBgW`tt!7xvh;gWcvca8v#R8#@+=&R#eNeNw^m+Q5sXD;r3fI3{iFBE*Q9_cNV5uHEt4G$T3Nw|b?Grc>ua>xC-C<6=Mq8eqUx&jtq(XqV$N_9*9ElkD9U04hf`~9lPaS27s)b7cNG@eS2(#a1BuM$SrNY%*p@O~&;;W6Qtc&7FHA~aRMz|7{ywpGdA{+=We&A@U-n6H8>VsTZSy$Ugn%vMvvUvdV|l&Hp-=M55jG>dipr~`4F9{#GlBqp43~MfO4syl3O$R<0H%B8TR+iv3lKAdS&B9=2Sr|%R-Al2#yOlE!9>S_nCNf~h`B_>gz?5s<XJHCtR=KcHet7kGWooS$|U@jr0c7yR855Lr&!PfJV};S5{JnyUtW3G;SkV$ofI@r9$<E~$=6|C#7QBG(})?_juf2Mc=*;Qz;ZFb$5?^&=|5jvi)53-w8Lk)EO6At<N>b0XT;tlgMQ(H+GiV>ax1b{MgAS|L{?}~!wHL)6(C8v#WkLk;yd7H?jPB<eFWvURv51K)xJo=5Hn(pQI_QuE#LA;ek#_xs3;R0(+u%?lP>Uick5X=t@O%y;nA0v=UFt_))r9Kv+|N_L<ELhvbx{kRn}7g{^nZ`=nkx^4g5ko;O~9`J-{^x&$qZPlI?DlZlF08&<*%oM9X9mEw4T6drB!1AS{sGEn;}Klb@=*SYB~U=ux&K%e0SvmdWp{eYV8GKqM@!UyhET34RR25PmDtDhU_2Rf3pi1=i<cpB#Ps@ZmE&W49a_Txd)fx<0IzeDgJNTptD!koxGicdy@vIPHODFJ6o;;_=0BaejF@zBnI8(eUzY84u4!r|~dKE|Pc^FIRDNa<Mu~mhs8z#pwJZS&hy|tKs?Z#if1p+v|^SKmS+w`Y&(Z{|x^>OUUs!879eUnVeoOS0|Sj<HhMPxm=ya$>neqU!0!D=c{CO{^Iof@@#b)0pQ_idHP~;a(0?rz=#6m5AWXo^k3np55Ir>>5T+?839pSyoi$F#l?$7v|5f&lk=0y_~ZggpCu7Y#*4*raS<mcr{gFYU93(nE|y7rvbem2QVRt8@$>8dc>4}p%~b&0JA0dE;WmM#y39-1V(f{33I9BM8{LG_q7377wStes;TeCU)d@=ksCKxHc9b-}Kl;nt_iz95`(MJ3AO05p^x@On_iq3?fx0~U%ZH!eyu(hwf?NTSuVA|vAW0Z}9ot7A-~9FMr?(&8V}{k)c(J-jmKVzxqw(q4$@yxStQId$q4Sr+@nU>=d6t|lma%>Gw>NKp{m;*z)Tj^Rv$IPW$M_6JbTOj29i1#-X2<7eFIFeX$zu6pxE#K?IA2{xi_1}Ta()H_cOG4=&M!|ifN%efO+P((ad~!jHX0xO^7h@EPw=JM?>31uTiHyd!@Kg{&vxH!YXw_G2^8FNY*;k$ep!{aXRp!<{sQ%czeq)FcTT(Gb8BXABA`4amG*3+YT}s&7s}|bSeV{b`IXJ|M>OH~;U>6q_voh&zrX+diRN78nVb#bALpEm&gmKRPsa2}?VgM-FU~IRVV-_@^YP95pWYCN)gI=*7{T<9$CrQ_;(Z7oPA}^Z00%K@cqux=InGAIGXw}L^1s5*9}qW2$>8kh&0k-?3*Y=7#MJQPn@?{({uL`bfp+;vpFY3-72k$ON6SqFRQOF%<c0G_?&0o)h9^!|Kw#4>t-{bj281`I;DtLOe#ECY{3F2p$39*s)u$@o>9Bxg!rqR+isZ{aEfR-#0#CxCy3!S}FcotPz&b@~nTS?lHkXPg+q80?J!6hSl#?J~2|3m64q&@9ceshs`fx4eDv*ZzX}QAAP#&D+ub7je`TXO!u6OPdVA=;A+yVR;$Z+WhMy3R+8eS*2Wq|b3g-Z726+eqUMzMpNglOQmw7Oz)N+11vmt>CI1p|9utp*o^GF{s)66h85J%J4^qrJyRF3wpoVAy?ixL1MLx_sW29k;(ayI4r@imSu{Sl|G_fE3Oq+AiW~vhu0<r!QZQhpxA<ZJ50)f4_t6FmV>H7;$Rfm4B7o#OWH)+7S&**I9&{v2)|9ZZsOHjpt2sD190g*ks%mXrPg>v_<zN=sUXvcGaF}y~Q2Z!JiP5JezB^Cu;2O2^?@)>FSogc*wsa-$8I0m-O0#;4YiUJhN<0<CZabpz2j6?mf3Ps`72RB&LvSAjA=~h982u!BhGmHdTLn4dQ^qFFYpDx)eH-Uke075Y=`UP$``1FpIVc!SeCxx$Q%;4RGPd=N%pyo)#WA#vV98<W+;Q2kR*R22iu$muOQ0em77RVdo{F39zKg#DQu&>WSWUAh6u?##(K5{z-kGKBnLG62Sg5?tfFb4{VfQMqiWf&Z=%273uBKa<>nwA|aHPbc$K5w1kn(U>J35zwu*W9+y{ugHTc|NhkumISOYPz`yZgU~DxkzMiN`1YNrJh%(*yFnwE~N%x&#HZVFhm{}7DgP3;~rR}#a%e!$m0AtPH=(9}2@Gyq|izb;T0cTTdI5oqAOzyOIM#}_*8r&`LAvhh&eS~;-A3stGpgCYm$5*a+8)YcD)d?nYEcbDQ7!rMrQeaSEbYZl$B(1n=i=cEMRw5O{68g{sqj6hZ<(WMZZGw$f<nwHj6YNRdU`PyADvXak;mYy5R)fC;nGN%(UBSlY*^}9gOd?dcK~&J1Z-Ai=xbuUZw}3@Utl9itQ1cRUCJ4eI5Y0IdJ)^%f+3|T}N@Nd3E*^uqnxWF@s>p;xF;{aXKVp~X_0A}_fela(BMWQ>S`UG@OP2|-`g`CLTvacnm8}6X0nsp!AWymnhyK<Jl3soIyGM0~v3M!T%QF9GkWhb%3V;nId3-62K*JJ)1p^y9sVyY<Lwo~mYfy&QGR`;d5P;pSR{Gp2q+)<Uf<(FX@I?WEXi!2QMelUI&-akqr^#~Msp2iL>U#gLzn4|vz)&M+=XRw>ewCvLi%mGpokaU8Uq<lC^XBbfmnW5pxz2bJRc4+rj~XB*pSa4=xr-CSuzX4lIIqP@ECC$8u6Cnyn<uDNKfnlVHsVz@5P5poXPv7whP~L^M&-3=8a@X2$KPk=mwl3aPn^NX<(4=`zkl(wyx2w?;7l9=NoIRS5dCt$bw=(nf#YXb>d|%=g76A2-VT_6INb(N0W;k+=p?EN<Xc45^2!`F*>=VgRwt!#8Bo@l4UhKRi>eCsVL8ai*ddXI&#)qV5Fo0MTg=PGGc!<QNL&ml!C}!6ITx6M(&MR+yEN1-W>Rg_Ks%x`DvIb<6cz272?%pB%a9K^|MOE<fD8oWdMX|PnH&8i(BIM+c1{#J^tstaH)53`-b>O%d0!1(bBDn0OyJLK;!P;W+~bB!@NfN<sW9x}Mb2Xh%cpZRJ<4NF^{jsmX6Yn-PDSQ&I*6{MNKSxmuM=nJAypOmT>*c7#0}bSsuU2dOsn*35^nOcbiR18_l1<SG5uAkM0SJsut#~QPfH4tJOY1sBARR4HmaPr(XF*m>S9Kq0WG|&vereu-=SuDYN7i0){6J2z{iYfY00{L)HWhWYDjDLMe}$<zld!Cwu87ccifrV5M{sk87{ye7QbU6DPNFY?~>VQjw$k)l5j|=6|h0kv#UPG+UHo1NZGG|$^cs6D9-)l3+JBEpibsBwk>e&tI>$ETSQFS^<ACgHYum<8xcp4B9IY?g-}s%7MpyX0xS4M5~)AM^2z^vtWB&gwtkC>IB>W+C=Uw-<THmMc_Vkwo#Nvf0CsDYLc{-8_Qn&r(`@BJSy*pLlnIiG|1vqC>B=&34>1HsiYdF9)?y`wFSD0&4yG3BdIKKoNmh^k7jyJ2WB9R5*U)n<cx;da+)-TT+1&rECDXzcBlp}NpFL}ho&eD`d?LvlKT=osj2$gzb*2$wR;*a;9$zHMffX&E^c7w%qfJuO+cR#UCu7?qZvGaej!jT2yZE$*$pF%eaFqoeWTYkuzh?wLwto5TWNd9BA_JHOD8Nlb2M#!=m<bOl0R1ek*edr$k+12<Da);6qFjnH$f;t+ttz4v&lY*z%3ji&>a!~}Y)l8_*V%9`b|tZTrWOri9L(lZ=2uI2Y%aPir!yqSZK!t;DAL~9vwGB@sU~PFuV9F2G$;I{Edn}!q`LiR2Qqc+XflMEjT&`;)e`EqppUCCfN|GlokCHk*h)bs1pAt1AWuQF0<CEvFMQ$kYmWLC$;Lx@t^?NL7vMn@Y%!lD4QuGIY-+{ra@m*3L*<T`&Xr{#FtoX;H3+R#F9=;F;jhw4ep!3*I;cr4*5lLMV?GZ-BZa{)P+y94c<q;XUgykkByKc;PV4&Ib)Qr2_@Ug`;khfBp__EO-v&dUMe^dd1OGf`=5}~O3CzETO-pgr0nG2|&gsETE>?P6EtM+Wryy)w$b1^2E@8c+O6*aX3ZJVeV2pG`$rh##<QM=2U!W93ydBJz97lW?&mKW+_DB#JLzm4NnYiHN%b=!|-bG^(6K(bBr*5Z|59G|Si~#gpQEqLGZEh#V(5i*k;6)J~?Foa%XEhqGXNv}kQ!(UDsn7SkbL6`!-J%^rC}cbyb@f^95G5i82*?GIe}NmKhkGXTp`%K1^H4Yn<PoWlr?e$VKk1IwE2f5mhARmgCdwQ6TzruLS|@?1gp@2al<riHY?bV^I^}245e5R}Y?A^-Z$o(%a0OC7A#&2(s@@{sfhQ%{=}G;Wt2QP9MF|1I<+Bh6d+0Vs8EP~X1dt+zi1PTa<7oT0u2I<(!8jS5d2EXi#>q0e1qOU1c*3Yaj0RL)Ch5lUhiA`ToDE%duvD;kpX{_%O*)xm_Y%u0We8<@4k9alZ89}J@G_(4Tuol`(%7ZXNS5_IDmuV&?y&>4^P_933ZR#s-rr3T)}#84&PCpR#7XtA$*#x?60?s6MW1LErJg{txxI=op@WQ&Q&ff(tVDeX%>^N4qmt@Y3|m_ni*g`mL1B=eKn_Ic_T;cO$Fo)S_C!6JS!z`wH_)Ca+}8oAW@CDdqed2dgJkNK4J5>#Xq&e<O~Dherw>(Qkcf2%Bx5Vi=e%vS1MZMby#i7VdeW>0ZK{N<GBpk@XZ7HM9Hy#a>d+cnYP{BI0fOfOw>Y$M5t{FMxO+;~QzJB(V%&SOi`khY5t8HIn^n#g34Jwj7wI@Pb7RfOf;5A3rOgDMISJQ9vlHx_#&~~%I<^rRtNGS{rdS7AMiE^CUU@*%i&_G-fwM$;GVOZ*;WHZLMMWBAAjdU%?lP%VbwPk{>U5pA#it$(<HzC4;Oom^R3C(h8nkobOCjleO_tD^5J)3ng0q70yYkqkpm9V^Ni4Ys0q5X1s*zK5i61#I`szwePnB2E2H34B&^O{3n5x?#f!Xe~!H$s~LlqTOQ~Sa&z0q)ds?pvo`PQk}BDEG3nGv)J{e6z5=WbgudNQtAj(igz0*M3gWSECoW$1zsj%oZFsn8lJI!kW41rR}y2GzlN7~#Nc01-rIDj|cCTFCY%aCB8Hfc3b{GyOBb6Q5l}7wZgQ^O8)5n)v5py14>B&iAyX2yRW`1nzy}*)s}Yg042`Vmk#33+)~7cxjAkgTpfnov4Aw8g`K_luVV)X&6G8d>`4gtbr!e5p)s*Ygv?)S0>9mi)%viOL~(atNRtrY9<z0=$0VpTWC9FVWUbV%14#8&C3dw!oC0mudJ(7BOv%9g=t#n^5mndW*t?u;}||nuStr>D&Axbn-Dxo>gF;6A>Y<6jF^X+@i%P9(;Wng4mlN(!Z#pPCIX^r6gSHPo?sklPPyDO95uI%{W#Bhz5xL_rrZEN8H~ny6*P`QE~lIZZXhtsF&oYY^gEgZkW)F$MHMYlkTGw0t6)1^CZC?LrjoD1HcJp+Z;NxU-U!n|bEm<1lzRuw<P!k&Y+(v6%7Mg$5$J@hmoej^9=ILogIg4VLE{o*85yglv0CocUe<5RL{RH3s)b2|(aV7H%#3R1xYIS$({{2<(wjAZ6%2LEKwB?hfSs;tUbW38XDyq_d8^f()xPY6Wn}3Eq;>68&^ESob$JArEceM&K9DUM&vCc{_8$5?@&qeD8WggN^PWB9nV#wvZDP0>8G+&jxL^#_oYfY7^MQ%OdXm6RLSqTXK<X#K;T8z$8??xAZv(x@HLw?OZ;KxUEat~(I64{NN2Ahu?mFj<^NM9Gnir_)L7S+Mv#3Nh=AAPukMR`*mHkK_&tv_<I3CD!UMZ2~2{g|;L^|U%T4%8NK|WnU@~<MlqTkdZplZU8!Jdpg+k|3I8c=P0^hKI%hbm)MUCW?iTAJC-VY2l;+7qM4w%KKS(inoeDt+X3`6gXL<~9)`5{_I=SmfUn1JoumI$*|zXbZb3`VocFYO%{K-m}r4XICY$Js|@sWq{05GJY3^$iO4j-^d8Lu2W*0?(_koxU%3>lC82m)9}euL5WG9*$d=0A{bgND@e)OTWuhQD1U5|OUDpKX^UfkCW>gMXv-?e@{0__O2;tIjFfSvsGQLcPvRzR`%5E_SenWpl&$<|nnE#i|5_QYOLY4Yc}<ELJ)+q&%_yN))RIz1i$y^$Rx%h|k&tvia(bGek*;KqU$z%PgDf*W4(t6n5Jj~H9w4@qm2FlKuTInkb4BWgThop~e4LHv`o8i?ejXX0S;Ilr?O_6_yhX|x?+f-b0u0;oiJ!-s-ZFS`HiWNbQhZH<4omz7R?*3@ga%lB(!=ZBFyDXkYFMAk)a8U$h@_TM;1^8fHh~qW!*`#FRz4RkY|3?*KSb4OD1b>tekU}~7T`i2Afz_pi$-t~;7UVw3e#Q6L<{PQ#0Sro!yMOX;z5I|23`js=R%{DA{Ea@MC!eCefSxu2{QeCE)Sxpba|lV6QJXkzs-RN=2^N#{XeCNp%=gW5lCxZNSzEJ=O)^fWH!24)h2&+-ser=gSuh`gipK}grPpitg;68RiL*^x>aai8bXB?Cn(7!*%Ed(kWS?}GCspzUI8&G0pCE}f$_CZ{j(ST35X|G`}G<|auqF;!PR~NNkjkS+#jQpj`Srh>Fan*U(0Bfuo{RzU-(1&UJ%8yL>qHW8fRlfW+M>Ku`$xxu<kORIjW<&whNyx0FZrQO-0yQwZrAl|1DZxN9*K$Uj2f*84;Sg0^IQQ(H7tT5Qu6fvLjM9X0zoWu%C+@8d0Q-bx&$HLBH5%&J6wZ*g+Rh4m^9XMJJ|o2Y-d5FFXwfSw5g6QuHLYy=MaKTo^_Whfr2=zOMqUf}h{~_5JVf-eF2o6dfrBWyO&{63TeAjSAVv+9~sWu}nO`OF$<vCrhADDU-n2j^=U4wxpQVFV>rUfqNd>2X3P*U7<e~?fGP3gA~u%32X7=%*DeKbU_qm$n19UjGV}TKq$xS5Zz-17*|=m*G=g*?XA;+;*QAPhPqpSpAF~I-;qSfVtJK*O~kpn*(K?RF2=_H4ilx>>tTJeIM(K!2!$?<-6I`8=*U`li28p|cfa7sNT|?O@^bjDX><Yk%HTWM&Qp`k_E54g4MUX#zw-`Lzq3Z2hTQ$1yUwZWnTmVYFa`idC#N%iv=_>`JvC294g;9rWAA9SQoDn|_^7mKC{_EP!ndE^z5g?pOKz&9z_aM6s)|>yM&}(`uJ3r-in)7mkm@1Vp_gNHfuicPLft5*l^T)bl%`>2@PTsXDxnR;zjimEo*_Eb5Q#GzYbeP8y`GJB_mG*pnXy~ayyg&EU}_D~%W(*Df&6by7>zd+Cp?%m%pIUljJwB}+%(IOMcLhxO%tGxH7hS1u<)zbYTgWs&)q3mjA#49&?g;}%jlzKB?x+|kV9oE%FqRcnp?Y|&}+*D#V{rL&fZ2;HLk<5SbA+AB%s3+;U4az|2Z}%U;MX&xgpIvHSwpr!(#Bzt)*}53<wQZ80?He-+3aB>f=^H-%&<W7U%+z33pj|>qOx8$=pF47W!?Oh2l$u9CQQNwmAx#bPC(Zr>HGOX23H=&Rf$;)dZ09gsj=Qc7s5AvJ2Z-NYXpmT}rJ|{5G>?@C7^)Rvy^o20+PXtOm@aIb1iqFOb3MUbB+*k<(A@Q)RRr0+@6<<K_-%9?|UDw@a7Tn?xLL^NwLrrr@ree4mxi?T`!*Yd>gqcD@%UkZAB7+}+nAD=IrZVG=7dw;8o|(=_LA1abdBBMp?kPHqDm>!7w0<4Zc%pmxV*yIfmE`LH`}sSp*v6RBWrJZ2O|^Bz=k?@on9Kf#}i957D8r$N})f0q{j_no!KL(dT2qmA=@2B7C2jk*A=QFDq&!fpmy&9cJAN3OMfLKT-%Nx{wp{LE)H-q~o(D-W~rX{&HeI2ntT24(7mJ)~T;wCTt<7+qji0`q4n47-^Ksf;7CUQ!ag3WhDXq<cWs0yM&#4ZYFaID^%kBVLV+6ex&_f6ft=bmY(7x^TS+_8#E!UIyySwr|Dg0R<k$#y&(^0U={Z95z6{07mgsz1&2~T#r1Ug&SxrHB9Fcy2}-R5reJBQ=}%Im!(Me+<Ksa_os=LURK%xrm&t+GbLZ~F!&|u7^Oc!zG;&L?uQ<;;V>~EWy=qcg1!krc($jl|9jbKb17;$noDv@J(ElSJ1c~=)fNSMh6hLe90u%h1K(N`Y7z#c_AD^=JJBn|ZLu<fk;L;hEcj|J)FS^jga1&T)+wGGJNzz<3us#56HaO*O|D6+h-loH$woj8Z;OUjX!8`<Mfa>e7;>Yz-9(sKs9#%K%|r9>;`~CQc1`12h9<r0*hs2kJGG@zhniI*Qiy(=&2p2MRBVIRvum~~=_o0wmN)VubbJ^kgA><eaB4;&Il}{w2zbDLhNLt1BlweAIVb?2@diJ6Hcq=ep+hXOrK3FvIfgO&VNdAC6QtFi@GplkfmiyG=S1>+NLYmkSFMm-wWOPxnCwlSU+;H7d8X{iRpLY@+g)`_2yS@!xt?;qQ@E6Rj@)cr^GF{J(~aVu>DZ?q>$7oT!>JZ`IOUo8oOYzzQPo$DsTz~d)+b~kl8K&8#P5vK=Cr-?m%1c(e3nA0o>!kW&LT8@A~alxwhnU9P~a#{n-^Z~ReY;5i+1HzUWKw`ZwWT1mgVBKM7>ogW4l3xMOl~Cb&9gc>wT5~g<P0BvzhQWIaMz3fS$?g8o1*Hy8Zxxr$YjF+Sw8@_Of>zu%OjfhoUWcayhBBB#9V$v=+b)&uoqaC-ot0EUl|M=Z$46s}f2MW09)F;|@U07$@3d#b8UMyaAc#Ac&3y&h2N(r!K4asup_qt1x2?k%A)4uop>DvG=pgAia4>$PNOayGAmsHtF!YiEdF>44Fn_^PEn!g&jnxLbO+xpQWGbdbcmN$bG0v);$d$iE?aKj4FgcCHPnta3>+BuB09v50#-CQcntdVba@0aU2S7Xzmp^1f8F=5Nh2dC`<~Q<0OLJ-bTqEMQOx1EJh7zi?U1_Ryi85kdl|ex7hRAvP>p!$%iJ^({Ts7<}-v6xi5!kFGz;A2suKLfC#`oli_Xz0Jo-?q|9x*0!*x3zw489(~&bX5dfsSNob^oY(nq!q@q8{8V@D*WfB$%WPn+P-G>JmxCe2bqzuXVlw9Z{sp3F5>E({;d`tM&2&^D{PeiDPRQgmgJAg>%x}><q$5$gg3WIR5&XO=o))9Ilmd;|I#T!6YqQ??-V{!f@V{YZkvfpTyA<X1fIiJ=1(!A+ZKDBC3F$Kw}+i*X}BLcO3Ivl@jbS}3|;EbkgwC9yAkV4Ch*tExbB(@kTQP23oZE6^KRD9vuHU09GL7^s@?9}*T-syE;yGCJ9(BR9Ta02|#Q<A{rwRFcN@96ccHJmUcMm_8;Ja5!AmrmAQb?T0_AxpiQW9<|f1La{a2BFG#*NzBdIyx67#GO)6mzgvIR8GWGnD?$81foU}y+Z`-F#KlrLT4yE<mkAXmWyEinCTN}&c1*v7%%t+bft;+obreWL5M@!T~M2<05C;p90qf2Hx>ImRwO;ygFpdo+mv*d@l**WFL>VV(4kVf-{>n#sZCrGM7*Z#@dJxU0|~t6Ln|rCVlv&(O7YBNSqj$_h%T<|JI0LRdCW5TR9bk|F`CN#YL(tNwypry*jgC?R!x8z)|dkA<@rkJT!p1htzX47@-x})kUO9UcdEy46IpN{Zff#dss<|XIJLrqDm)f#OuYdO7K|_I4uqpKWMr$*vSE-)h}9kp+@R$#xc-lJ-@L4+ohtL7G9w;K^IvoJJ2Q3q!gAai)Hipyz;?s{DK}6GqeOU!T-Yvne$H)^l-KR9pE|AFyqkf81nFrP6(bBY0~{qDOlK&%5wLdVW@tJwDS?RUs3tRLP32Ty`~pM0JAsoE`tcb3CVJq&`)-0Pyx65?0%{oWOe(E}u1ydz>K>;+5MAlg8R!l#!Z{kKlGaNx4$aj|8UB4dJiQ2l;e@TU7#m`=Z$v--*dyN$eywSWu~l$&nwtmjUFfY2yDbH&R{p!R4I@$9Z!qXczTvU*2E>T0TJ*A)B7Sj^f0-QVSVjsvlQB4-PisU<(hL<|_5xPbbv$^rxVF77&HU8p8RY(Ul@yF{XatYH-q6)(5O=1vyJAMzU|Rsh{E3d5Vh};%0i@?p8CyboxA058MCfLOEJ?V`H~TFtN|7rCumC-cbxUB|w%>~Y>>NUVkpmgP;zCN>?vg64(D5NcrvGc=SywRmi4|GnXXI;c5q#xPgZv@7NXZ2}MV~VCs8Sz9yMiu0N;O*WP7H~8WX&TCql}w^5oQ$Y2`j73G09!4VT>s%5r-A%<K#*g(Nub?87^ag>~Jy@`kFL0gTT-y6fEkdOMhn!55RzU&MB)$?q<@DYe1#Mi}1V>&c+z@ymTD*fuW&waenHu!`8_4wM88*DddmnKA_ulDPOesUqg3_kw9<c1o3)O13Vke+f8sKkIXo*rX&z~pr6jjTPoIf3PL&dw<Aen4|;zF4%YW7U%UT9PeA~We{`r>FY6+v?JB?(W#Q>nMr9HCg6!e4IX0)HR*RU2Q~rc;5>UYt>TT6|bD=qr>%`#B8H9%uQ7=N5S#^&?>xrnh+9U~PQ9DW@xx5CTF@l>E_RBcndHo{|6%N76YxfU<BgO+>&@HrBr&-|SYv{vpUgMkAa!9!zjOI=BJ8JD0g>&uVDJW9=+PIt|4NybGd4Xrsg$H;K1gDDT%4B1oQEod-*=Vsyi&J`;G3>eUL&Viba*e1GqawK?1me(t7<L#{q1HUTBGJrNO|toqs!IAd(71P2#!3HZZ3G@o8Iu?Y={M9+h_Ry+90BEzqPACpX1nrC=e}=;?y}>Tj&xt7Pe?4CX2fqyyEyGWJ(>+jIjr1}kXwojz~+ZaQWH7_e7U9$xS80KyZfdaisn{=$@j|g7IsV^iEJ}Ndww(Mk{G?(QxG$?PpJflC9_M-KLehK-<eFFvtM4fO;kthPI3h7tW&coGW3Cny~yr2D`tx#auV)N648HKm9XU8UFJFSoBxQwi<ky{?dem*T`t3%m^=u2g0p(~MVAX2$o40J-&)``<y7|&=KcU&D)<k<6|1TV*T5w{lywfR9rg-yJ?FpzVjAIgU?Q(3vAqy#;3-bbH!?YV@qxIq#`f;+UGD(*EBI$kCx`v^VD}yky)n8yD{f2@BTozh6R09xQ#2!_WPvWHw22>yESlG3M-fRK^%B$Cjj$(oO-r?aqm)0OjtMqIaneePV5=7j5a{u9v1T^V8;rVQ{62baskx7tV9scq#MkpGttWz>85Armp0=>WZ%l{egtc@b8+%f0aA1}@vSDeoWatt|NqdQK$Puy@Mh|Uc@uBdq2*D-GPN%htAw%|r;C+2E?ZXsLh_kIYrG_ASe%e%0|0!;ef_3mHb+?#@Cb;QZDpzWbf8DJIXV#rFzgm})JAdwoZ-DwGu<?dW!of5fbxKL(WnEFr#Z6XNlEpa2GK3eQYN~`?x_hK@1={S=2aKmfI*L9;#uWH}ELBC<s1yfrHAIyRA)-eFdX4<QGY|@V*4KD+BN%FxfC0B%4B|N&&b?8?{z6?9BLa0$lU|Nw>`hm{JjTp2Y~`W*WQ<HmB<o!DB{RzV3+W4X&!9z8<0MN8%MHGLLTbs`$ytx~&h810y@1q^l}d%bLz5p21<g;CCXcw-nux#gy*~KL_lBj?ca;2L>6~9VCuCpKBG2fCKJiI<x5{_rdMiIHpgmVWmaf$Y)Avuo?sj1HY<cKM#7o>jWPTGF(KJxQB$2hEez!hjX7-_z#VMoy$<?ERvC5LH8a1E0#=*s%FfpFoWm193w#Ay$4b2rDu!yAEGv^)yc_lj$#|v%n9a}`5v%R4!#>hzKFOYbzg+t4Bx7uYA(!}SVcj<?-k_<w}0YLvHAiPJg-=bLTjLBq&CQfw4@>i(Xj6YTneoz~vH}T$7YH39R1$Sn*ZsQZ@`&t(B20(jWhY6R4k}9h}U*UjW+ka_R^W6wulha1!eZK4fw9A`as8CjGkk60++7r8VDI#FGiY72pf$Z2ar?zyPDBB!cyEw6qfHyNf&vp0v`ff#gBE11%#ka3nv?rR~jMp6K$$>dA!U&i*GTIY)eywclr0cPsYYzSDxVlmI*_UwG=FYGUsCPC!20-)HM}4%~iF2*TZ8V(JpCDhlO*bN*f-S?@)D_p*(NlSMhPg)UW$cVlzu}2dwy`1TJ?_N!$%6~Rds>Kwd;KJ%gG-R}#MX~<X>L62GA9*B2;D`<U|0F&YYv5hu*4PS)UBQ5sBt1DwHYX8bXO%VO%0lNrv^==6WR4ERRblJ);OZgN(+~|^EWSHt#fI2TXiiZtsur+H18a9yY6!B1Pw&0Rk&xftq0!NtnbWILg6>-*$*uyqk)hH4XIID_|P!quI@|6uugZIxhE;j!^K+$`g6g4uqjZuFHsdt`{}*dH)SAnb<2cl0i`UXL}=5FODCk=i?}{VVVS&5r+_K3=aa@eN;g#ekjav|oI{)-a9aY^D4Finmk!|%>Q+bR9@$>%cUcI>V_4zM6Y1HS&*m8J+}w?YMHc0m{~-`>b!OdJMMb*MFYb`N6PDMqcilI6cn_7Ww+y6Jjlz0U<qPDRD<(;}$~h?FhzUgZ=xAfnjgv>ZxEjd73zQpG;4+2-P(oNm0evp^Ss14UeR-stG*uOhrWC!P71?0Q8yf%$OmB9oP9=Ku3KC)wE$M?h<-rPc4@s5XoYUUuzup;$#k+k;3dyn8f0>kwY(=fWqk~NnLP0(X80l9BFbsa-D8!Q?#sb9|3of2vZIZbag3!$V>G%J5_xe-#w+|ox{OPyXKfMWm`tbgjx4#0DW=~Fsm*<lUd&+Pz0yvCcDQ_*Sw)>6G{ByNB88i3XkvGd)xwKo`8ab7)Wq?CtZnO}tuFy27bcDKAZNZHoQ$1YV(_$-W*Pscv19c$`MyxO|kty<TWY|x)U-N1Zeh34^0}wVa%DudYg0Fv&>l!0aVAx9B78>lyNm%TW81vhh>?N#^qhWm`Hb}S7io&X{qKre`jBL+RQG7+%bZ9UJp|N36h61|?DQNB6lMAh0J%Be<3^ONe`ilA@v63Tg($(FIG~({OLj&jcd9lU%>#*}lf#EHYC0F-!JUtLhN7S4)C#U8Wnq9)n0EISrqqvL%iTmvq7HSfEBI*xC9u`W_`jAVQL98gisEi$>2TZd#?AH{nsRyL-q!3kT1fY0G6-3hhfzV-`7IJ6_=n|~n5ac1|wl;YY`MX=|w~udrd52<%S%X%xM)KzE*PdNp!ettxBf_yYI!xp$DbUa(JdnAJcah!zQYi`bu?VNNCiCl#8<MqKkww%daZ~o?y*|ZkbtXKB2rFqItQw7B`l_oWQ;Y1mT3@g&?XkH=X2jBNyK>35h|9xR4$&#hs3BIOxMALr?)K844mqnWwADOUTSSv-M(t|v>G8yWj0D>wh}ErA8QdR^S67$Ay~v)BtA?$UB6{{3^R1xI%!D}^`7edg&qj(E7YCir@GrWc6$q7gkuVff7=|j6os3^#C;@v-ggY}gL%*BGoVv#bYD|fF!E2V0eL<V+wtB9ikyOw-vNn~K^&Iu6{@M!A`Z7_BG9*T*f8_KFMvc$fus3fIWgsFiu@9a=fLY@rQL#CZZZB<J7)MSPa~)wqvNu#{^N9Ve17R?vr`Y4ddXEc9U?B~>2(HLWi-f@v=-Mt#VyGXs=uG*XG=f$r38>~p$5Y{+*l=b%#D2R|GPZ2-Axaw_5HTH?p1cfL3Z}}tt>N`IRrk&UqgcDd^m<mgQy>hmLju#@d9kPzph7LQV_N~PBDRW*9VX$rDR>8zX7CNR{MIjI=m=n`ti@%$eHP<}rMSx6A2dS=ifH4lUWApmNf7F+Px1(wYAPDlpc<BX(zLOy#ou-4px+SEF=7pCW?8eeXjarsR<DeimD3QrF*an`vKDW9B=Xu#Mwfbd4V~x#f0YK^IHhqrFbc12k&LmpCM4*(`ev%#+y<+HAjAGIHY3sp5jmnRqRxgj4U^&hRE0v+&GwOsg*6pBdFaemzdQIA>IQm^7X-jk?T$AHeITn)J~~EO38+#AW2Xti@*iC{mU?j-JX#+^{WqomqYl&i{!9L3mGWv9L3cSSo!NWs>XX)uPtBWM8j+g%22D+gbSh|vRK#Hw^Q`HOg7Z_Ry9%`^4rX8m=#()b1NCV(7|k13%6Biv=E33}9iG9ic!J7pA^OyTMQurVLzD1gm|{-w4zFd+3jxhu^no=N1<sg`gygIg(%e3FlQ4)w=ROexY9G;wd~+GkdV4J`g&(`9>wT`}ne`Ye3^K85Eb6ug<M^U&lX2LihQkC4)I985b5KLaE;sBxqKw*<t4*K#j0_yy&{DFAmL4|vkhAG*LLQa90fal^0lx}Z#`7*EZxe0O1!KA%^S3vYFe!O~D2wB^p+<$heoBop?3SazLN<9ajnCyZ8OYMJ2>T1%>6|SL><QVD*gHTx(#8lgAw2Zw@TySGZ^{(Xa-nN0;^sH+vogzhy_8QA2^9I{(6U1JEn6k{4`HYfG=ml&Tz8TJ%@q$KW5*8E2NhhlX0T<@<DqaF!shU}VO)S1#!*D$LVL8KhZnJlT=nG4`wmljOfTfCaS?$0IIBbd&KohNYr-zz7Ri6pnPxEZS|Nvn8elsd@!V@gAJ+1>BNNZv#^rU&q?pVTnwX-^XwV+~Y4ZxXN8?fB7P$j^Rl|_x?phqPT+eIQ1ZB)2*P_1Q>g851Ho2neWdwWFwBJ@pV*yXww~T(f0#3Doa(@sgcbMbq@N_fLRxS9p(JIdu?~1fBb&Ew)j8gX?udSQMhy!SfE5~LIbshIdZQoAinpyi^w>J#bw#~hkaR7f7ThsZeCv*kSYx@}eJj@2U#~jM*?%6YR-nQu&5Xd5ayssseb{o-d{}GMUcC`a$3{Pop9Z0I#W|eZN;X-*FDDzOLy8HOPF~GG<V~lWrO*Qg~#-pocr=P5OaYo&=_C{?sscQrOr+1^ah3*`>|L1MdZ}|w!JNmlYL$FcRq2K?}EU6<vXAq8V2j_p<r7OmDE3L(*UHQ`K#PdUl@-IVteXHv>MEmi3a-MiYPIu$j-B~nEUNKWMswOz|UMWu$LyJwVh~At=fzB3at6o~;2K|>Jc?WLNQN<5k<D{-QqKtjFE_KYGWS{3!s_Dhkbc?}z@%m#fNxb%4`O((bw;8u`7@3WWIXbARtfHHU8W-kvTVi^LZ^;$R7aFW;<xMMPas=qir!1G@;ozF!&erlygF|@sOkHo(VL)`i%(Tr&)Oa2=D&fL<ikyO0GrDji-v!OB?F6UTX?`86AXbg5TblUg_UxbeZqj7om<#N7OM8$Op)P1NZI~4W!>MV96x60c!exoB%{?7IZ?Gf&E-AKqK0FnY>9pBgQqI|Z%qD7YBqe@a91+~T^hnkZS@O05sy=8090Ui+H;2F$w5}G&WT5Wu)u|QfyrZgH$#0bFz7uS&TC0!=?@VYje!3#K9Zp6UI3!-Yq#1o&0G6q^LteY-`bo-M{o<3}E#n6?z8w~Lz2N_;+TY$<gzV^HY?I(eRm6=OU+SxG`Ug+H0GlW4!5QK^01purP0^td7AYRXH}NP_q_~W^2aPmcTm1mv(xm6A89}>Uo~R~hHqH}`37T!|(0F$XHd-zJK0c#RGECO`_z6W6l@va06i@~?utByA@w>OG&VAC%+TmW&aJ$#;l<MP2UUkqJgV7QSMgxGRf@~IVw4l}}C{|dri$~imychvZZ1@P9&!;u(Ts+@H9<bYB%&e@(V*U`>{~>GnZVgn^w@bZ0s4=Rq!;+@`T^hme?XJZ!J>-F7qH&vfB%QCuLCQcjnkKfvfMUdKGEb#2q08Og_M{<?3N?z3>}V0#u}P5D#f)m-!J|GHmwSpDrVcQQh3)gCs;O?vZ;I7OVi!`PWrydKdD4e>k32$+RPkDBsgT6?ruv9JKYScsPr2bN(t!zm8l|p*;L62F;7jjNJO<gB=GV8CAhWhfsw5bB67wmrd*_O9J(Gk62V9wi!BhW!Dj3#YMLsg?>hx18_iwJEeMw|>q#dwy96HDY8FQoPRinxiqQ=&FFOHy^)ngb<c1cV&tFWRV-NF%p0|uwLX2;xPqKwBuA3uEfd~E;v+wb9<v+(ENU%v~{9#GmTDCfzEL4FPvYTi`SQ%i%wKE1|n0EgW7>Xvlbt3FhDcNwU!X}c<X1?kep&uMn+WSRe$oLIhzcF5hhzp-&JTkc_nIIgeqh^rfu?IMZMxH$l*Z{&+}GV(4&j=0Eo6eBnDf96NWKM`q&qfvoL@94?7fMQ0QfQ=*unXZ&%qcRLVUmMs`5c=lM#Md+7B@y<AJrE1P|2sP4k#Vy{h-0l0j^0?u?3<%1c3t=0bzF4<C8dMR2;M-|&%~8CjPl9@#)F}8*o`3@r0Ch;%FA##CospQk)a*M?Y?R3H}o=ZEFEbQ3?3>hk)>d<@ZtrF7Ft7PXkgebomu-h{l=}YLi@6q!>;!D{4wU=<YgIbLAXytX=ohcH%G}ioX1yU5Zb8G;PF{DCCV6hZtW3VqC%lI#ft($Yqz#S3NVrcluULMQX+DvGy;K~u2a{OkAS9MQW=1ZqczM%-pCt!C)nklB$$<v_rkl7_o>60NTZD*oKo-WiHM9zm`1BADUAHO_$1(o<9jyL5K$bqJO5XZr9RO|c3iPNj{P0$ti(F6x&+OI-V7lE%77_1d^>S;Bdidd8;UhPxTPNv+DyjWqN(<7>1M)o=R`(ab8lh1He&cA92}hiv~gzR6YP#JN6Fw^+_gasd3lly&gcX8oa4vRxXp;On|s>uiBGOOWefrFPn~*NT{u`TOI&FeG60J90p@x<_huK~rMY*@yG@OHIB1jXp*9aFg-08Zz+rZL^<u{482R4#%y)g%zeGT^POy3oPTdF~EiV!<uHCMy@ajipHsW@i{-Tu)S;*edEv`ip1K1_97<l8Ulji=X3VkQvet^lFSpD@4v<iQGjCzeOW;imwcjC{zv(a$qo5Rp$wLl1S(E1<<2$WKs9;$PAdFi_b!`DDB)f7|vI=j2~tUE0bh<|qP8Sm%!bGJ`-`*7*A`!=Ra{~10g`}pRUHy_`;|LM&?VfszTch8<F;Cif+kv|;W{{u+yZ`OP1go14=@=ZChz7??FSs&m3%9k-@7I_w0#~ItKV}w;4K)Sf0-u3*Wranp%)afFM8=J#|K5AMjB*l_yLyAGSO*)3W6x1%(vWzawRP&g^4lSO?3)d3_^dXuFtuU!(dy1Rw?AbCp?ei>S&&HmaJ3KU1UVqcq{pq8+{!i=gzgcf?q9s}lLXKjOOYj&YP;HagQi{!E#14??lW6O~YJ%2B!d??kOz3iIZA_9aUjzI(LAfL<Zht1!&x>1U2mMZO0-K^}l($)Rl~f>zaXgf2t4nG%??I|ell!Q?<qZ_eb+I-diLIP^;J=Qe?cXqmIXIgl@Q1?@R50$y4pnq#ubXJrvMH3-s_@@M+eI9``{?8&Z$r=44J=>a$;Xc=G&Ty==8>Z(uqe~z_^Av{9cfNyn+#zAO@f`RmwQXEY{&$;v2eOH@CIYF>@uzvfHiY7s1A)CVH}quuN>joRO^$x6sBqGWFUpUlDU%t7R<B<BfcDa<yc%YK<;yZk8W+YX6O)f>o)Ry&|$znB1QZ2Q`}V)q5}oLHv`vhG1RV!+xbZcHj2DG2wa{#2B}U=OkAG)2zqo|iqaT}HhNIe^294oT0Q6CZf5JaE4p#C8JwRo&mpI|InM%Q2XXs3`8puu4@(|#%KdD4g?yp4N~-~?En!->JG>dmqpc9g+A1x|%91{rB~v)OI#b>=%d%%})jJ*vF;ZPiqqxmekU{@_eEEDN<xt2%LMWwp@*Y!h{vGGb-bzO2{k5Eod#j<OW<9Iu8f}*4y?Asns6DB>=xOe;b(`+%yYfT{6_RAeg4^lb6^^uZ%9(dQcSWe$`a(R>DZIg_4sx;cE7Zu;$rs)jq)8a65za7SMVJ4}sp0z~rVHk<xxkoBZR{VEQ@XS?iQi(>KCHySYaUg4T)o!_d;n6D>xnA?I>;hb?LAwJq^yW>VMnb-==4jth+rF9#!YpEnAyq5lgG%5@xQVQJfzTvvEGMqM;`=lvynIdu*i9ssi6TfNgr3(B>~HmdL2BDrxa+hT~d<mx^<QFvQz0CgUWM(`a_G#DE~)ewbBI8f*68?3yXq&`F&pBT&1nlx(rU+{Mku!z4qMq((v3=&2j05V#I)Ei=W1)!4w?k)hHy2+A^o?=r4RNMZ5s<QG`hW22P6wWs6WIAp9wi|7N{b7lKk4dw2%gjSUC!$x<b(Ok5K|v4DWcL-zL{K3i95oLGN<`<t&II^2RDk941pF;HA{?7Mr-^kf&^;%*l#>dj26^ajsk?5VngUJqCZ+aKO8IN^IW2ntNMJa24V$|*DWSILdMg7dx(a!6Ow-`|_^B}@!W;NR2TFGw+E57ia)916yVe70wQv%BsR`p!K^Gv&^a@w6~gG6nESFV=Yvy=RW19^zN^XQJ0m!GGl_v{(W&9u9ZZ6H%&yfFIOlf<_Rl<IKg2#v51G&$4-AaR0$YB2Uqtuul4pbOkQ*jjTG_iDOoe!|!BxZw6GY1u3&1XM-?$vRU5rDd*p{?+wVy|F}kub}x=^q~Gy-*AcC-9;<=4Vp|WeHZk~7wMvNnv+o<m1?^=#tk-UR5}WCZ)RAG#_z;?crSb<vaq)#(U1y+Il?)tGqaA|F(Ib`ATSeWUa5qFpmil#MzK-n<o=nRSo5kZ1<)>rd?gEurpuz&pwu>v2`4(=uyWy6E9;xs!#s_UL)bHBXFK5^2o)-V);g}~K!A&#_p;Ws!(1@0^j^tA}WJlK+AVwyUvXln7%F`{U`CVMS5vQwF?Uz?Oahl3L6-3z|k1x*jkjeg;XXqzKqx&P%q!LHtuw8mx5!EgJa$m$x2MO_oblzoC6Vz{Bk8RC?<JqU0)|l?D=rhyCmdS%5agi>~CgV9h9JKE+;x2IGI)ftjL}G|Nvut<h<etJ+k1Y`FmGR8(2n`7<5ba0{r|L^S>N07i4IUd=9)|7C`a_%=ae13TPCIKARdrb`sZQvDI{EuS1DDQvC}1fFH)*z#<3juY1Zj_q<<QvqdARv9$){K;*Rgr1>;Y?E4$y_|Q+c0YQGC?wqyqB95XWZWwi$GXviK`Tx!Px}J&8rsF<68oieMbFD~i7c5b_Nk3R$Zt-9YP)vwR?GVus~MG{!QL*b|tnb)Lun7?qYTV|O}jHVE^n5w+gG(CM@espV>gjq~V_^q08PTqiVQKOBzl52bZuun2d6S=Z4{oqfU9F+TI)@9<0*r+4HSVvga(SsU4q`RpojqJ!+qB*1nqxdX$~({+T`U^;qpj?a2W5c~P$AskYSBm5`FvK}fr5kFXHEXo`;jKJwU4{<u-gFSWliLXAgJV9{T)zscIzxHkk99Tnhzan*KBJZgYm#^q+#-oF7ylBN(C>~(n8GTI~SuZZTuGC?sX-1Z&II+m^%f~s{ke4D#^NiXv*Y096Jr_z9NE!)@jQtzlQL+2Bt4gm=!c$Lb8~hcv#Jjuqn$CUl_gRCf`jPooD~f9C--uLThb{zpG@^XFN|#qXh_Z{)LQJ1@t@4bw`4qFv2!>%;jwco4v!lLA#C38<r5bbBIdA{uIin^I=llzziK07AL)rfiQ+9B=S`-rq95vq9-emYnW20$0?RHepi`8^8?zV%O>L)kl%%B|em%&JIe4LgVNnI67|KP*dF-dbVG$!#cJ%2o(OA8~F<X@gb+PO%?xphX~*ln|HvW}TOB3}!2D<W`C-26t416LfPlYDE}Y!!d-KF0a0o-)1HMYc?5$c|W<3&R|iB?S`^7JmGL_ke~f^eB>bwoC|wk(jVL#*iTxi2AF3Pj4%NHU@?M8qj?X7`_qn&qk9u+Tr4}c_%G?QD(aKU}YoKAqe%7Pbt>+SD)@lbubhA8`9TVI!T|8=X#hG`i{qUoMAXOE)pCJP(G9p%cQ7)$k`Y%k=p@S4j-{fdh%ZvYYNr+8+~`8I1aCp%}#h$ac&>KMk1qQ!xG=Zgri4UPT}Dlf=_-hs{xCsdS#8`1J+9nfS}nPo%10t>j@W5W^C=_>u9~+B*(16aC=%Z7(m631N1E~t^tLP#RVr1v`}c@9|szldkI(QZx6H>aBd*Y$QU%)Nh;W*(^F-m)&qh=k`LDCm=duH)aH}33TDmjFxEnR2n00xL3kW>{j1@!Lm|(_1P6gOqZ8dIUmDmBTU2KFvKdeQrRWh5rD-!ry$MI`K7USb7kN~~Z>7DCxcOYO-@!|Kt7x4Bv@8{v(TM@*4gKJuirUJwFkG;StrH;FAc#{MhZwfKQTt%z&ZZn8WtiY!ymblcw<pv9&&GMQCuA#5S<%ED)%{`ERJ!769)@APljlYgLZ%xZ#X~IO((Ou~O;M~TH)L3z<@dFX6=G(B=aMQwezg!=a~P_`Fm&hl&6!1N@dsm8TbziYtU9=aLatN9J8qq8bWH^EDP`I4no&a=(8zX8EG8VK=v%;p3YZy&NUp;W5%U)B3P|x{Uy4_D^nU>-m6RU"
PLAN_B85 = "c-nnfO_SR;621FZpys-w_#u%ZGbe8<&gNie%Fb@8_QC>zri2}SnIJWzr2OCW8XzTkQnk9whyWV>@%r_n{(L9I!<j~F`tIQe5pVcAy$&>*mbwX#9w;sKESu6&Luw*js=k{{H&dBJNfyV+?!le1lbmMDC$K@A2^M7|Y(I~R#4yqzN68OG-!+#<@$^x&vz>(X3)EbMoTpPinm<T1a_-bg$a<ntsJ<N<!p#CZ;gpb_7WGIZM)KyZ_rNcg{#j{HGD$P`N761Yw660k&oyOvtm3pz<3b*aovbuIaTTZgD9zJ6&a<p2RB}kFdKYK0Dw6y=>q8^EJKNPE&UKPU6;362mPi>DsnSsz?{y?8CtYh*Yq`tol$74phd9frhUGfSqC@e$Z8@6hQc9#=w=R_HJvyO?s8+NuRJ|+mq}oSR)TyQ-igmuvbXHTH9rjs~)_aL-qFC(@)h^vrUP<NeX?sl#n={>1H@%!fN`p#T3eJh&G1A#AV0frgBq1l2t3#aZ(_L0aR9A<+RI-SYDk+MT(n@K6lFgJaWR9oF-a8)YG%etYPT^D)yJW??3aLu6^ic0;SE)m!qC=k5g{+EL?y_{BQYP~{D;97Wh5)C;L5S^sq8DJNsRM?iG#%jaGRgtS71UOwt%C`mZE8bSOeX?n`ah^!QKb5jw&F9*mV}wC82Y|3-Ekx6RjNt+JWBneR43Yqrnhz@K7aaoBTP5UIC>)Wj7QX|UgJziXW7gi-F&NCA9^HNoT!0Ib}K&h>-|eh5PHOJzpMWdeZaAOrmwRZ=??i)DH`~nwF}oMUd(h7_1rW<(>a_79fkJo#|iG~zT?j8kLVM-#^rAh8OEWDCiJKiM#CQ3mUyci8^gBjG#WnSZbf*Tn*$C@A<XMpO(AX<)dlyv1hld<HJ|_TulJ$lj>f*eMjD>H+Zy4isUI)sVW|VA1f+;iE@WF?qiZB=^uuIY*cg{&X*o&G(yut=>T1z2Yo#^cbVe*%baRVm%Gb>M1$H?arls0UaTY}p`<>vgutQ@eS0y>4FdHHDmBWCPVMbP_{u$-d<ckhtf?a{bM;JYB#cv#OBP(ifTV)Zz;;|*t@OYoNZylk|=1gU4I-KKBeqtbzkj>3A@pXpx$fv9DHR~^OY{9f6D(_ouBVdL+1QgtXH*j=_Gw>`>CXeV1xaIQn20In}Etdk?Z8w0G=~Xo|Jn3ILaqJsF8QsNuk7GX%E<Zpt3N}xHixmDgAZZu>uN~h(ocj^k?pv{jD!45XnG5RTzR78#c0kJiX*wTPz#F(qH$NBO7)DDf7k@C4P%y+x);A1y@i3Y*p7=Wbqm}kqjQxu^NqZvu=tBt5S}3XR)y#B)LZQ!w-Wqn(0xP2Gk#D|c1o+r@k5xdyV`xbckD$8<*G{IPS10z#*LsQ4mI%3YYrK?39v0vUJvUS?yGl3x9KEHH-{SIBR&sI&v%PPC)p=)iU3|#)zGOo)Tl|l%0D0(}hYQu<2taQX<4=wKdOUZl$6>xXKh7Y8mP$Ni`@ij%(M_)gnL!7*Aq>#=%5$Hc2UG=jRu|0oN740ntKk6RK`ltUfBMDy!o<p!|BYcUyCajz+)O4|>wz*@1~+GiAQI-0qHVMjUxTR+kOdcNv`x}$1^Fp2e)ShzsROtC`S1*+xw!^DJc;*Ow!gcU!>}50w_|f4ll4do)*X>C_{e8*D?Ty4`mRF;mAv=`_Z0A*hq4}}TILfL(hb9v19($dJZ{WTcKz70=GsQzd}RQ$>+JpTgbrRkf-pi7Em-Np(=J&jRmcWpgYbCHF`L>D-EWu^czS(NvZ0a5{J8X6=PA54ubk>@^+S&bWP4uJm4jUX&gg;_Y@j>1vK3zz(88iVOHhn;s1Q8*mg>)g=Ei&!_Ss+{>$TS{x0Qu8;jVSe1|q?<c%}gCvgimzeQM?S>@auoI!`tMs>HVJM1w_7S|#C-e#D}i7=Ig#D?LhU33Lf^V9?U7yp9+)EFx(V9urr*gw`c5w6|!H7Dxb)W)0zhfjrG_G&n8n0KOF;G1Fxiu#2La^$~U%p*!%ob@z<Gv{SuIbtARXO#txr8hk5XA+%XQb7RC&zVLvfjuMXbp6&t<jk|Hc1DJgTpi>6xjXb9li0^p1jmklS;iMIwtKu+W8N^y+o_NRkmc%uwfyb9X-Y`+Q;;<$sXNeDcxnjB#CIQ#LBaCH;tW3k|VgO{7M+px(m+b|#&TYrK3~X_f1E9lvzU0_%zD4TXjs(hZuS>cf&=n^X8NG($ExxV->*h-7U2%+n(OI?xLGSz2^=*OA##aJEyws+y7Y0a|$LwZ_W<?~BY{Rme@G9!r&TWaY^VVeXZIJ?t$8PL<*+@$zqD{O>9#_qUo7mP;3P8w}_;U>YV38)C2`F2I+E%=8UgQPEe(CR}i#P0;*!{cPiVyRO5Y1h{E~7CNWXubV0VtAQ16+WcLR=PpPI#x0$FApXc9A)*=S_WUJ7*qPTHNQ=mZcagLSM(X72K|G983v|qz^E2yz0Bt(0tbq|ED)MUW;zL-4LUqo&AeKsOHi3*sw4V>2M*baN(wn!y`Ago9zw2M|vxMf}Ffyu3VXmR|hw}pbI+d@{3&j;zcup?VKvG&fKc6kW92UILN8(4sR^nv?0HFEULu6%ern^rtPXDyol$t{O*~|iDa+YmbtJUraL|E+vIPWE_6=-9saVpd!@MR9p}rPwk&xU-U=*8?SGbctZxx-UvE~SkGU{m36y+&4*_BW*U+Dy{_91of5T93Xp_Ix=IAr*6X$T#@o;g9^T#j$!O)s{G(yA~mhq4pRcow!WSESM6}O))mK-*~i^qY>BP^lU?aZ_OI|o=1qK4s80db+}PULXc8K&=n(5f0WxTgFjR$(TnjC9y}@8Rx$!`Q4bX-H}}sQA$O!-bG%X_}QIS&BY=46u>SJk3?ZZ!f-!+z5snbGOE@eR%in-CsYuAbt"
STAGE = 0

def embedded(data, expected):
    value = zlib.decompress(base64.b85decode(data))
    if hashlib.sha256(value).hexdigest() != expected: raise RuntimeError()
    return value

cp = types.ModuleType("_dual_continue_frozen_core")
cp.__file__ = str(ROOT / "gpu_e5_dual.py")
sys.modules[cp.__name__] = cp
exec(compile(embedded(CORE_B85, CORE_SHA), "gpu_e5_dual.py", "exec"), cp.__dict__)
PLAN = json.loads(embedded(PLAN_B85, PLAN_SHA))
require, emit, sha, signature = cp.require, cp.emit, cp.sha, cp.signature
read, atomic_json, atomic_npz = cp.read, cp.atomic_json, cp.atomic_npz
PARENT_REQUIRED = ("selection.json", "identity.json", "amendment.json", "environment.json",
    "benchmark.json", "budget_estimate.json", "progress.json", "epoch0_comparison.json",
    "best_encoder.pt", "best_products.npy", "best_dev.npy", "dev_pool_scores.npz",
    "test_pool_scores.npz", "dev_export.json", "test_export.json")
ORDER = "all query microbatches then positive+negative document microbatches"

def local_plan_check():
    p = ROOT / "GPU_E5_DUAL_CONTINUE_PLAN.json"
    if p.exists(): require(p.is_file() and sha(p) == PLAN_SHA)

def isolated(parent, run):
    a, b = parent.resolve(), run.resolve()
    require(a != b and a not in b.parents and b not in a.parents, 2)

def normalized_file(path, count, width=768):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    require(a.shape == (count, width) and a.dtype == np.float32)
    for start in range(0, count, 1024):
        v = a[start:start+1024]
        require(np.isfinite(v).all() and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-3), 6)
    return a

def selected_parent(selection):
    history = selection["history"]
    require(isinstance(history, list) and len(history) in (3, 4))
    for h in history: cp.baseline_gate(h)
    require((len(history) == 4) == cp.epoch3_allowed(history))
    chosen = max(range(len(history)), key=lambda i: history[i]["pool_r10"])
    require(type(selection["selected_epoch"]) is int and chosen == selection["selected_epoch"] > 0
        and selection["accepted"] is True and history[chosen]["pool_r10"] > history[0]["pool_r10"]
        and selection["best"] == {"epoch": chosen, **history[chosen], "checkpoint_sha256": selection["checkpoint_sha256"]}
        and selection["audit_used"] is False and selection["selection_biased_dev"] is True
        and selection["fixed_schedule_updates"] == 750)
    return chosen

def score_proof(path, split, bundle, selection, identity, parity_sha, selection_sha):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {"pool", "scores", "query_ids", "model_sha256", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"})
        require(np.array_equal(z["pool"], bundle["pools"][split])
            and np.array_equal(z["query_ids"], bundle["order"][split]))
        scores, pool = z["scores"], z["pool"]
        require(scores.shape == pool.shape and np.isfinite(scores[pool >= 0]).all()
            and np.isneginf(scores[pool < 0]).all(), 6)
        require(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == selection["checkpoint_sha256"]
            and json.loads(str(z["data_hashes_json"])) == bundle["manifest"]["data_hashes"])
        cfg = json.loads(str(z["scoring_config_json"]))
    expected = {"kind": "e5_dual_gradcache", "version": 1, "model": cp.MODEL, "revision": cp.REVISION,
        "code_sha256": CORE_SHA, "plan_sha256": cp.PLAN_SHA, "base_weights_sha256": cp.WEIGHTS_SHA,
        "selected_epoch": selection["selected_epoch"], "pool_fingerprint": bundle["manifest"]["pool_fingerprint"],
        "catalog_order_sha256": signature(bundle["order"]["products"].tolist()),
        "input_fingerprint": identity["input_fingerprint"], "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "similarity": "cosine", "amendment_fingerprint": identity["amendment_fingerprint"],
        "selection_receipt_sha256": selection_sha, "epoch0_parity_sha256": parity_sha,
        "parity_amendment_sha256": cp.PARITY_AMENDMENT_SHA}
    require(cfg == expected)
    return cfg

def validate_parent(root, bundle):
    """Full completed-parent proof; hash selected files, never load parent optimizer."""
    require(root.is_dir() and (root / "checkpoint_manifest.json").is_file(), 3)
    manifest_sha = sha(root / "checkpoint_manifest.json")
    manifest = read(root / "checkpoint_manifest.json")
    for name in PARENT_REQUIRED:
        p = root / name
        require(p.is_file() and not p.is_symlink() and name in manifest["files"], 3)
        cp.verify(p, manifest["files"][name])
    selection, identity = read(root / "selection.json"), read(root / "identity.json")
    chosen = selected_parent(selection)
    require(selection["identity"] == identity and identity["code_sha256"] == CORE_SHA
        and identity["plan_sha256"] == cp.PLAN_SHA and identity["base_weights_sha256"] == cp.WEIGHTS_SHA
        and identity["parity_amendment_sha256"] == cp.PARITY_AMENDMENT_SHA
        and identity["input_fingerprint"] == signature(bundle["manifest"])
        and identity["input_manifest_sha256"] == sha(bundle["root"] / "input_manifest.json")
        and identity["amendment_fingerprint"] == signature(read(root / "amendment.json")))
    parity = read(root / "epoch0_comparison.json"); parity_sha = sha(root / "epoch0_comparison.json")
    require(parity["accepted"] is True and parity["version"] == 2
        and parity["products_checked"] == len(bundle["order"]["products"])
        and parity["dev_checked"] == len(bundle["order"]["dev"])
        and parity["identity_fingerprint"] == signature(identity)
        and parity["portability_policy"] == cp.PORTABILITY_POLICY and parity["minimum_row_cosine"] == cp.MINIMUM_ROW_COSINE
        and selection["parity_amendment_sha256"] == parity["parity_amendment_sha256"] == cp.PARITY_AMENDMENT_SHA
        and selection["epoch0_parity_sha256"] == parity_sha
        and selection["history"][0] == parity["fresh_product_metrics"])
    cp.portability_gate(parity["query_parity"], parity["product_parity"], parity["frozen_metrics"],
        parity["fresh_query_frozen_product_metrics"], parity["fresh_product_metrics"])
    progress = read(root / "progress.json")
    require(progress["phase"] == "done" and progress["epoch"] == len(selection["history"]) - 1
        and progress["attempted"] == 250 * progress["epoch"]
        and progress["applied"] + progress["skipped"] == progress["attempted"]
        and manifest["step"] == progress["applied"] and manifest["epoch"] == progress["epoch"])
    checkpoint = sha(root / "best_encoder.pt")
    require(checkpoint == selection["checkpoint_sha256"])
    cfgs = []
    for split in ("dev", "test"):
        cfg = score_proof(root / f"{split}_pool_scores.npz", split, bundle, selection, identity, parity_sha, sha(root / "selection.json"))
        export = read(root / f"{split}_export.json")
        require(export["file"] == cp.record(root / f"{split}_pool_scores.npz")
            and export["checkpoint_sha256"] == checkpoint and export["scoring_config"] == cfg
            and export["tokens_file"] == bundle["manifest"]["files"][f"tokens_{split}.npz"]
            and export["pool_file"] == bundle["manifest"]["files"][f"pool_{split}.npz"]
            and export["test_labels_used"] is False)
        cfgs.append(cfg)
    require(cfgs[0] == cfgs[1] and sha(root / "checkpoint_manifest.json") == manifest_sha)
    products = normalized_file(root / "best_products.npy", len(bundle["order"]["products"]))
    dev = normalized_file(root / "best_dev.npy", len(bundle["order"]["dev"]))
    proof = {"source_sha256": CORE_SHA, "plan_sha256": cp.PLAN_SHA,
        "selection_sha256": sha(root / "selection.json"), "checkpoint_sha256": checkpoint,
        "products_sha256": sha(root / "best_products.npy"), "dev_sha256": sha(root / "best_dev.npy"),
        "manifest_sha256": manifest_sha, "identity_sha256": sha(root / "identity.json"),
        "parity_sha256": parity_sha, "selected_epoch": chosen,
        "input_fingerprint": identity["input_fingerprint"]}
    return proof, products, dev

def optimizer_for(model):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01)
    def rate(step):
        if step < 25: return (step + 1) / 25
        return .5 * (1 + math.cos(math.pi * min(1., (step - 25) / 475)))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, rate), torch.amp.GradScaler("cuda", enabled=next(model.parameters()).is_cuda)

def load_warmstart(model, path, expected_sha=None):
    if expected_sha is not None: require(sha(path) == expected_sha)
    cp.base_model(model).load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    if expected_sha is not None: require(sha(path) == expected_sha)
    require(all(p.requires_grad for p in model.parameters()))
    return cp.parameter_hash(model)

def warmstart_receipt(root, identity, saved, mixed, fresh, qstats, dstats):
    cp.portability_gate(qstats, dstats, saved, mixed, fresh)
    receipt = {"version": 1, "accepted": True, "parent": identity["parent"],
        "identity_fingerprint": signature(identity), "portability_policy": cp.PORTABILITY_POLICY,
        "minimum_row_cosine": cp.MINIMUM_ROW_COSINE, "saved_parent_metrics": saved,
        "fresh_query_parent_product_metrics": mixed, "fresh_metrics": fresh,
        "query_parity": qstats, "product_parity": dstats}
    path = root / "warmstart_comparison.json"
    if path.exists(): require(read(path) == receipt)
    else: atomic_json(path, receipt)
    return sha(path)

def write_manifest(root, state):
    names = ("identity.json", "environment.json", "plan.json", "parent_receipt.json", "benchmark.json",
        "budget_estimate.json", "warmstart_comparison.json", "warm_fit.npy", "negative_pool.npz", "negative_pool.json",
        "best_encoder.pt", "best_products.npy", "best_dev.npy", "last.pt", "progress.json", "selection.json",
        "dev_pool_scores.npz", "test_pool_scores.npz", "dev_export.json", "test_export.json", "budget_stop.json")
    atomic_json(root / "checkpoint_manifest.json", {"files": {n: cp.record(root / n) for n in names if (root / n).is_file()},
        "step": state.get("applied", 0), "epoch": state.get("epoch", 0)})

def selection_for(state, identity):
    history = state["history"]
    require(len(history) == 3 and state["phase"] == "done")
    chosen = max(range(3), key=lambda i: history[i]["pool_r10"])
    require(chosen == state["best"]["epoch"])
    return {"selected_epoch": chosen, "checkpoint_sha256": state["best"]["checkpoint_sha256"],
        "accepted": chosen > 0 and history[chosen]["pool_r10"] > history[0]["pool_r10"],
        "best": state["best"], "history": history, "identity": identity, "selection_biased_dev": True,
        "audit_used": False, "fixed_schedule_updates": 500, "warmstart_parity_sha256": state["warmstart_parity_sha256"]}

def export_scores(root, split, bundle, q, docs, selection, identity):
    checkpoint = sha(root / "best_encoder.pt")
    require(selection["accepted"] is True and selection["selected_epoch"] in (1, 2)
        and selection["checkpoint_sha256"] == checkpoint and selection["identity"] == identity
        and read(root / "selection.json") == selection
        and sha(root / "warmstart_comparison.json") == selection["warmstart_parity_sha256"])
    cfg = {"kind": "e5_dual_continue_gradcache", "version": 1, "model": cp.MODEL, "revision": cp.REVISION,
        "code_sha256": identity["code_sha256"], "plan_sha256": PLAN_SHA, "core_sha256": CORE_SHA,
        "base_weights_sha256": cp.WEIGHTS_SHA, "selected_epoch": selection["selected_epoch"],
        "public_config_sha256": identity["public_config_sha256"],
        "selected_checkpoint_sha256": checkpoint, "input_fingerprint": identity["input_fingerprint"],
        "pool_fingerprint": bundle["manifest"]["pool_fingerprint"],
        "catalog_order_sha256": signature(bundle["order"]["products"].tolist()), "similarity": "cosine",
        "parent": identity["parent"], "selection_receipt_sha256": sha(root / "selection.json"),
        "warmstart_parity_sha256": selection["warmstart_parity_sha256"], "training_config_sha256": signature(identity["training"])}
    scores = cp.pool_scores(q, docs, bundle["pools"][split])
    require(np.isfinite(scores[bundle["pools"][split] >= 0]).all(), 6)
    target = root / f"{split}_pool_scores.npz"
    atomic_npz(target, pool=bundle["pools"][split], scores=scores, query_ids=bundle["order"][split],
        model_sha256=np.array(checkpoint), checkpoint_sha256=np.array(checkpoint),
        data_hashes_json=np.array(json.dumps(bundle["manifest"]["data_hashes"], sort_keys=True)),
        scoring_config_json=np.array(json.dumps(cfg, sort_keys=True)))
    atomic_json(root / f"{split}_export.json", {"file": cp.record(target), "checkpoint_sha256": checkpoint,
        "scoring_config": cfg, "tokens_file": bundle["manifest"]["files"][f"tokens_{split}.npz"],
        "pool_file": bundle["manifest"]["files"][f"pool_{split}.npz"], "test_labels_used": False})

def snapshot_for(path):
    if path is None: return cp.download_base()
    require(path.is_dir() and (path / "config.json").is_file() and (path / "model.safetensors").is_file(), 3)
    require((path / "model.safetensors").stat().st_size == cp.WEIGHTS_SIZE and sha(path / "model.safetensors") == cp.WEIGHTS_SHA)
    cfg = read(path / "config.json")
    require(cfg["model_type"] == "bert" and cfg["hidden_size"] == 768 and cfg["num_hidden_layers"] == 12)
    return path

def experiment(args):
    global STAGE
    local_plan_check(); isolated(args.parent_run, args.run_dir)
    deadline = cp.Deadline(args.max_seconds); root = args.run_dir
    STAGE = 1; pins = cp.dependency_pins()
    inputs = cp.locate_inputs(args.input_dir, args.extract_dir); bundle = cp.load_inputs(inputs)
    STAGE = 2; parent, parent_docs, parent_dev = validate_parent(args.parent_run, bundle)
    require(torch.cuda.is_available() and torch.cuda.device_count() >= 2, 5)
    require(all("T4" in torch.cuda.get_device_name(i) for i in range(2)), 5)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.set_num_threads(4)
    device = torch.device("cuda:0")
    snapshot = snapshot_for(args.model_dir)
    training = {"epochs": 2, "attempts": 500, "batch": 64, "microbatch": 16, "gpus": 2,
        "precision": "fp16", "encode_order": ORDER, "lr": 1e-5, "weight_decay": .01,
        "warmup": 25, "temperature": .03, "reverse_weight": .25, "clip_norm": 1., "replay_tolerance": cp.REPLAY_TOL}
    identity = {"version": 1, "kind": "e5_dual_continue_gradcache", "code_sha256": sha(Path(__file__)),
        "plan_sha256": PLAN_SHA, "core_sha256": CORE_SHA, "parent": parent,
        "public_config_sha256": sha(snapshot / "config.json"),
        "input_fingerprint": signature(bundle["manifest"]), "input_manifest_sha256": sha(inputs / "input_manifest.json"),
        "training": training, "torch": torch.__version__, "numpy": np.__version__, "pins": pins}
    root.mkdir(parents=True, exist_ok=True)
    if (root / "identity.json").exists(): require(read(root / "identity.json") == identity)
    else:
        require(not any(root.iterdir())); atomic_json(root / "identity.json", identity)
        atomic_json(root / "plan.json", PLAN); atomic_json(root / "parent_receipt.json", parent)
    atomic_json(root / "environment.json", {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version,
        "cuda": torch.version.cuda, "gpus": [torch.cuda.get_device_name(i) for i in range(2)], "pins": pins,
        "precision": "fp16", "all_encoder_parameters_trainable": True, "training_arrays_copied_to_run": False})
    groups = cp.content_groups(bundle["tokens"]["products"])
    STAGE = 3; cp.seed_all()
    model = cp.model_for(snapshot, device, 2)
    pristine = load_warmstart(model, args.parent_run / "best_encoder.pt", parent["checkpoint_sha256"])
    try:
        # Mining is always warmstart-fit versus SELECTED parent products, never base-public vectors.
        if not (root / "negative_pool.json").exists():
            fit = cp.encode_all(model, bundle["tokens"]["fit"], bundle["order"]["fit"], device, 64, root / "warm_fit",
                {"identity": signature(identity), "checkpoint": parent["checkpoint_sha256"], "split": "fit"}, deadline)
            cp.save_npy(root / "warm_fit.npy", fit)
            mine = {**bundle, "frozen": {"fit": fit, "products": parent_docs}}
            negatives = cp.mine_negatives(mine, groups, device, deadline)
            atomic_npz(root / "negative_pool.npz", negatives=negatives)
            atomic_json(root / "negative_pool.json", {"identity": signature(identity), "file": cp.record(root / "negative_pool.npz"),
                "fit": cp.record(root / "warm_fit.npy"), "products_sha256": parent["products_sha256"]})
            del fit, mine
        proof = read(root / "negative_pool.json")
        require(proof["identity"] == signature(identity) and proof["products_sha256"] == parent["products_sha256"])
        cp.verify(root / "negative_pool.npz", proof["file"]); cp.verify(root / "warm_fit.npy", proof["fit"])
        with np.load(root / "negative_pool.npz", allow_pickle=False) as z: negatives = z["negatives"]
        require(negatives.shape == (16000, 16) and np.issubdtype(negatives.dtype, np.integer)
            and negatives.min() >= 0 and negatives.max() < len(groups)
            and (groups[negatives] != groups[bundle["labels"]["fit"]][:, None]).all())
        STAGE = 4
        if not (root / "benchmark.json").exists():
            opt, schedule, scaler = optimizer_for(model); model.train(); durations = []
            bench = {"order": np.arange(16000), "cursor": 0}
            for _ in range(3):
                deadline.check(); torch.cuda.synchronize(); start = time.monotonic(); opt.zero_grad(set_to_none=True)
                batches = cp.training_batches(bundle, groups, negatives, bench, device, 16)
                values = cp.gradcache_backward(model, *batches, scaler, "fp16", check=deadline.check)
                cp.optimizer_update(model, opt, scaler, schedule); torch.cuda.synchronize()
                durations.append(time.monotonic() - start); bench["cursor"] += 64
                emit(benchmark_step=len(durations), seconds=durations[-1], **values)
            del opt, schedule, scaler, batches
            restored = load_warmstart(model, args.parent_run / "best_encoder.pt", parent["checkpoint_sha256"])
            require(restored == pristine)
            atomic_json(root / "benchmark.json", {"identity": signature(identity), "seconds": durations,
                "pristine_parameter_hash": pristine, "restored_parameter_hash": restored, "discarded": True})
        benchmark = read(root / "benchmark.json")
        require(benchmark["identity"] == signature(identity) and benchmark["discarded"] is True
            and benchmark["pristine_parameter_hash"] == benchmark["restored_parameter_hash"] == pristine)
        opt, schedule, scaler = optimizer_for(model); cp.seed_all()
        state = {"epoch": 0, "cursor": 0, "order": np.arange(16000), "attempted": 0, "applied": 0, "skipped": 0,
            "history": [], "best": None, "phase": "evaluate", "elapsed": 0.}
        if (root / "last.pt").exists():
            state = cp.load_checkpoint(root / "last.pt", model, opt, scaler, schedule, identity); deadline.prior = state["elapsed"]
        estimate = cp.budget_estimate(benchmark["seconds"], deadline.seconds - deadline.elapsed(),
            updates=max(0, 500 - state["attempted"]) if state["phase"] != "done" else 0, reserve=3600.)
        atomic_json(root / "budget_estimate.json", estimate)
        if not estimate["accepted"]:
            emit(benchmark_budget_rejected=1, estimated_seconds=estimate["estimated_seconds"], remaining_seconds=estimate["remaining_seconds"]); return
        def save():
            state["elapsed"] = deadline.elapsed(); cp.save_checkpoint(root / "last.pt", model, opt, scaler, schedule, state, identity)
            atomic_json(root / "progress.json", {k: state[k] for k in ("epoch", "cursor", "attempted", "applied", "skipped", "phase", "elapsed")})
            write_manifest(root, state)
        STAGE = 5
        try:
            while state["phase"] != "done":
                deadline.check()
                if state["phase"] == "evaluate":
                    save(); key = {"identity": signature(identity), "epoch": state["epoch"], "model": cp.parameter_hash(model)}
                    dev = cp.encode_all(model, bundle["tokens"]["dev"], bundle["order"]["dev"], device, 64, root / "eval" / str(state["epoch"]) / "dev", key, deadline)
                    docs = cp.encode_all(model, bundle["tokens"]["products"], bundle["order"]["products"], device, 64, root / "eval" / str(state["epoch"]) / "products", key, deadline)
                    metrics = cp.evaluate(dev, docs, bundle["pools"]["dev"], bundle["labels"]["dev"], device, deadline)
                    if state["epoch"] == 0:
                        saved = cp.evaluate(parent_dev, parent_docs, bundle["pools"]["dev"], bundle["labels"]["dev"], device, deadline)
                        mixed = cp.evaluate(dev, parent_docs, bundle["pools"]["dev"], bundle["labels"]["dev"], device, deadline)
                        state["warmstart_parity_sha256"] = warmstart_receipt(root, identity, saved, mixed, metrics,
                            cp.vector_parity(dev, parent_dev), cp.vector_parity(docs, parent_docs))
                    state["history"].append(metrics)
                    if state["best"] is None or metrics["pool_r10"] > state["best"]["pool_r10"]:
                        cp.atomic_torch(root / "best_encoder.pt", cp.base_model(model).state_dict())
                        cp.save_npy(root / "best_products.npy", docs); cp.save_npy(root / "best_dev.npy", dev)
                        state["best"] = {"epoch": state["epoch"], **metrics, "checkpoint_sha256": sha(root / "best_encoder.pt")}
                    emit(epoch=state["epoch"], best_epoch=state["best"]["epoch"], **metrics)
                    if state["epoch"] == 2: state["phase"] = "done"
                    else:
                        state["epoch"] += 1; state["cursor"] = 0
                        state["order"] = np.random.default_rng(42 + state["epoch"]).permutation(16000); state["phase"] = "train"
                    save(); del dev, docs
                else:
                    receipt = read(root / "warmstart_comparison.json")
                    require(sha(root / "warmstart_comparison.json") == state["warmstart_parity_sha256"]
                        and receipt["accepted"] is True and receipt["identity_fingerprint"] == signature(identity)
                        and receipt["fresh_metrics"] == state["history"][0])
                    model.train()
                    while state["cursor"] < 16000:
                        deadline.check(); before = cp.rng_state(); opt.zero_grad(set_to_none=True)
                        try:
                            batches = cp.training_batches(bundle, groups, negatives, state, device, 16)
                            values = cp.gradcache_backward(model, *batches, scaler, "fp16", check=deadline.check)
                            applied, _ = cp.optimizer_update(model, opt, scaler, schedule)
                        except cp.BudgetStop:
                            cp.restore_rng(before); opt.zero_grad(set_to_none=True); raise
                        state["attempted"] += 1; state["applied"] += applied; state["skipped"] += 1 - applied; state["cursor"] += 64
                        emit(epoch=state["epoch"], attempted=state["attempted"], applied=state["applied"], skipped=state["skipped"], **values)
                        if state["attempted"] % 25 == 0: save()
                    state["phase"] = "evaluate"; save()
            selection = selection_for(state, identity); atomic_json(root / "selection.json", selection); write_manifest(root, state)
            if selection["accepted"]:
                require(sha(root / "best_encoder.pt") == selection["checkpoint_sha256"])
                cp.base_model(model).load_state_dict(torch.load(root / "best_encoder.pt", map_location="cpu", weights_only=True), strict=True)
                docs = normalized_file(root / "best_products.npy", 50000); dev = normalized_file(root / "best_dev.npy", 2000)
                export_scores(root, "dev", bundle, dev, docs, selection, identity)
                test = cp.encode_all(model, bundle["tokens"]["test"], bundle["order"]["test"], device, 64, root / "test",
                    {"identity": signature(identity), "checkpoint": selection["checkpoint_sha256"]}, deadline)
                export_scores(root, "test", bundle, test, docs, selection, identity); write_manifest(root, state)
            emit(experiment_complete=1, accepted=int(selection["accepted"]), selected_epoch=selection["selected_epoch"])
        except cp.BudgetStop:
            save(); raise
    except cp.BudgetStop:
        atomic_json(root / "budget_stop.json", {"budget_exhausted": 1, "elapsed": deadline.elapsed(), "stage": STAGE})
        emit(budget_exhausted=1)

def self_test():
    """Synthetic CPU only: no transformers, network, real inputs or checkpoints."""
    import contextlib, io
    torch.set_num_threads(4); local_plan_check()
    if (ROOT / "gpu_e5_dual.py").is_file(): require(sha(ROOT / "gpu_e5_dual.py") == CORE_SHA)
    checks = 0
    def expect_error(fn):
        try:
            with contextlib.redirect_stdout(io.StringIO()): fn()
        except cp.Error: return
        require(False)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__(); self.embedding = nn.Embedding(31, 8); self.dropout = nn.Dropout(.3); self.linear = nn.Linear(8, 8)
        def forward(self, input_ids, attention_mask):
            return types.SimpleNamespace(last_hidden_state=self.linear(self.dropout(self.embedding(input_ids))))
    def batches(n):
        return [{"ids": torch.randint(1, 31, (min(2, n-i), 5)), "mask": torch.ones(min(2, n-i), 5, dtype=torch.long)} for i in range(0, n, 2)]
    cp.seed_all(); a = Tiny().train(); b = copy.deepcopy(a); qb, db = batches(4), batches(8)
    qi, di = torch.tensor([1, 1, 2, 3]), torch.tensor([1, 1, 2, 3, 5, 1, 7, 8])
    origin = cp.rng_state()
    q = torch.cat([cp.encode_pool(a, x) for x in qb]); d = torch.cat([cp.encode_pool(a, x) for x in db])
    loss = cp.multi_positive_loss(q, d, qi, di); loss.backward(); end = cp.rng_state(); cp.restore_rng(origin)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    values = cp.gradcache_backward(b, qb, db, qi, di, scaler)
    difference = max(float((x.grad-y.grad).abs().max()) for x, y in zip(a.parameters(), b.parameters()))
    require(difference < 3e-5 and abs(float(loss.detach())-values["loss"]) < 1e-6
        and torch.equal(end["cpu"], cp.rng_state()["cpu"])); checks += 1
    expect_error(lambda: cp.multi_positive_loss(torch.randn(2, 8), torch.randn(2, 8), [1, 2], [8, 9])); checks += 1
    dup = {"ids": np.array([[1, 2, 0], [3, 4, 0], [1, 2, 0]], np.int32), "mask": np.array([[1, 1, 0]]*3, np.uint8)}
    require(np.array_equal(cp.content_groups(dup), [0, 1, 0])); checks += 1
    # Same microbatch stream is necessary: consuming fresh dropout RNG changes gradients.
    wrong = copy.deepcopy(b); wrong.zero_grad(); cp.restore_rng(origin)
    with torch.no_grad(): [cp.encode_pool(wrong, x) for x in qb+db]
    wq = torch.cat([cp.encode_pool(wrong, x) for x in qb]); wd = torch.cat([cp.encode_pool(wrong, x) for x in db])
    cp.multi_positive_loss(wq, wd, qi, di).backward()
    require(any(not torch.allclose(x.grad, y.grad) for x, y in zip(a.parameters(), wrong.parameters()))); checks += 1
    require(any(not torch.allclose(x.grad/len(qb+db), y.grad) for x, y in zip(a.parameters(), b.parameters()))); checks += 1
    with tempfile.TemporaryDirectory(prefix="dual_continue_synthetic_") as temp:
        root = Path(temp); parent = root / "parent"; parent.mkdir(); run = root / "run"; run.mkdir()
        isolated(parent, run); expect_error(lambda: isolated(parent, parent / "child")); checks += 1
        warm = Tiny().train(); cp.atomic_torch(parent / "best_encoder.pt", warm.state_dict()); pristine = cp.parameter_hash(warm)
        expect_error(lambda: load_warmstart(warm, parent / "best_encoder.pt", signature("wrong"))); checks += 1
        opt, schedule, sc = optimizer_for(warm)
        require(opt.defaults["lr"] == 1e-5 and schedule.lr_lambdas[0](0) == 1/25
            and schedule.lr_lambdas[0](25) == 1. and schedule.lr_lambdas[0](500) == 0.); checks += 1
        for _ in range(3):
            opt.zero_grad(set_to_none=True); cp.gradcache_backward(warm, qb, db, qi, di, sc); cp.optimizer_update(warm, opt, sc, schedule)
        require(cp.parameter_hash(warm) != pristine and load_warmstart(warm, parent / "best_encoder.pt") == pristine)
        opt, schedule, sc = optimizer_for(warm); cp.seed_all()
        require(not opt.state and schedule.last_epoch == 0 and all(p.requires_grad for p in warm.parameters())); checks += 1
        # A real two-batch synthetic epoch: pause after batch1, retain cursor/permutation,
        # numpy negative sampling, dropout RNG, optimizer/scaler/scheduler, resume batch2.
        fit = {"ids": (np.arange(128*5).reshape(128, 5)%29+1).astype(np.int32), "mask": np.ones((128, 5), np.uint8)}
        docs = {"ids": (np.arange(32*5).reshape(32, 5)%29+1).astype(np.int32), "mask": np.ones((32, 5), np.uint8)}
        fake = {"tokens": {"fit": fit, "products": docs}, "labels": {"fit": np.arange(128)%16, "dev": np.array([1, 2])}}
        neg = np.tile(np.arange(16, 32), (128, 1)); groups = np.arange(32)
        one, two = copy.deepcopy(warm), copy.deepcopy(warm)
        o1, s1, c1 = optimizer_for(one); o2, s2, c2 = optimizer_for(two)
        identity = {"training": {"gpus": 2, "microbatch": 16, "order": ORDER}, "parent": {"checkpoint_sha256": sha(parent / "best_encoder.pt")}}
        state1 = {"cursor": 0, "order": np.arange(128)}; state2 = copy.deepcopy(state1)
        def step(m, o, s, c, state):
            m.train(); o.zero_grad(set_to_none=True)
            batch = cp.training_batches(fake, groups, neg, state, torch.device("cpu"), 8)
            cp.gradcache_backward(m, *batch, c); cp.optimizer_update(m, o, c, s); state["cursor"] += 64
        begin = cp.rng_state(); step(one, o1, s1, c1, state1); step(one, o1, s1, c1, state1)
        expected, expected_rng = cp.parameter_hash(one), cp.rng_state()
        cp.restore_rng(begin); step(two, o2, s2, c2, state2)
        cp.save_checkpoint(run / "last.pt", two, o2, c2, s2, state2, identity)
        resumed = Tiny(); o3, s3, c3 = optimizer_for(resumed)
        restored = cp.load_checkpoint(run / "last.pt", resumed, o3, c3, s3, identity)
        require(restored["cursor"] == 64); step(resumed, o3, s3, c3, restored)
        require(cp.parameter_hash(resumed) == expected and restored["cursor"] == 128
            and torch.equal(expected_rng["cpu"], cp.rng_state()["cpu"])
            and np.array_equal(expected_rng["numpy"][1], cp.rng_state()["numpy"][1])); checks += 1
        expect_error(lambda: cp.load_checkpoint(run / "last.pt", resumed, o3, c3, s3,
            {**identity, "training": {**identity["training"], "microbatch": 8}})); checks += 1
        # Dev labels cannot affect actual fit batches/gradients.
        x, y = copy.deepcopy(warm), copy.deepcopy(warm); cp.restore_rng(begin)
        batch = cp.training_batches(fake, groups, neg, {"cursor": 0, "order": np.arange(128)}, torch.device("cpu"), 8)
        cp.gradcache_backward(x, *batch, scaler); cp.restore_rng(begin); fake["labels"]["dev"] = np.array([31, 0])
        batch = cp.training_batches(fake, groups, neg, {"cursor": 0, "order": np.arange(128)}, torch.device("cpu"), 8)
        cp.gradcache_backward(y, *batch, scaler)
        require(all(torch.equal(u.grad, v.grad) for u, v in zip(x.parameters(), y.parameters()))); checks += 1
        # Full-size FIT COUNT but only synthetic8-dimensional vectors: exercise the
        # unchanged full-catalog top16 miner, duplicate exclusion and dev independence.
        rng = np.random.default_rng(42)
        fitv = rng.normal(size=(16000, 8)).astype(np.float32); fitv /= np.linalg.norm(fitv, axis=1, keepdims=True)
        docv = rng.normal(size=(32, 8)).astype(np.float32); docv /= np.linalg.norm(docv, axis=1, keepdims=True)
        group = np.arange(32); group[1] = group[0]
        mining = {"frozen": {"fit": fitv, "products": docv}, "labels": {"fit": np.arange(16000)%32, "dev": np.array([1, 2])}}
        negatives = cp.mine_negatives(mining, group, torch.device("cpu"), cp.Deadline(60))
        mining["labels"]["dev"] = np.array([0, 31])
        require(np.array_equal(negatives, cp.mine_negatives(mining, group, torch.device("cpu"), cp.Deadline(60)))
            and (group[negatives] != group[mining["labels"]["fit"]][:, None]).all()); checks += 1
        # Actual parent producer exports and manifest, with fabricated vectors only.
        inputs = root / "inputs"; inputs.mkdir()
        good = {"mean_cosine": 1., "min_cosine": 1., "max_abs_diff": 0.}
        metrics = {"full_r1": .2, "full_r10": .4, "full_r200": .8, "pool_r10": .51}
        hist = [metrics, {**metrics, "pool_r10": .6}, {**metrics, "pool_r10": .59}]
        file_names = ("tokens_dev.npz", "tokens_test.npz", "pool_dev.npz", "pool_test.npz")
        manifest = {"data_hashes": {"synthetic": signature("provided")}, "pool_fingerprint": signature("pool"),
            "files": {n: {"size": 0, "sha256": signature(n)} for n in file_names}}
        atomic_json(inputs / "input_manifest.json", manifest)
        amendment = {"synthetic": 1}; atomic_json(parent / "amendment.json", amendment)
        ident = {"code_sha256": CORE_SHA, "plan_sha256": cp.PLAN_SHA, "base_weights_sha256": cp.WEIGHTS_SHA,
            "input_fingerprint": signature(manifest), "input_manifest_sha256": sha(inputs / "input_manifest.json"),
            "amendment_fingerprint": signature(amendment), "parity_amendment_sha256": cp.PARITY_AMENDMENT_SHA}
        atomic_json(parent / "identity.json", ident)
        parity_sha = cp.parity_receipt(parent, ident, metrics, metrics, metrics, good, good)
        parity = read(parent / "epoch0_comparison.json"); parity.update(products_checked=32, dev_checked=2)
        atomic_json(parent / "epoch0_comparison.json", parity); parity_sha = sha(parent / "epoch0_comparison.json")
        selection = {"selected_epoch": 1, "checkpoint_sha256": sha(parent / "best_encoder.pt"), "accepted": True,
            "best": {"epoch": 1, **hist[1], "checkpoint_sha256": sha(parent / "best_encoder.pt")}, "history": hist,
            "identity": ident, "selection_biased_dev": True, "audit_used": False, "fixed_schedule_updates": 750,
            "epoch0_parity_sha256": parity_sha, "parity_amendment_sha256": cp.PARITY_AMENDMENT_SHA}
        atomic_json(parent / "selection.json", selection)
        products = rng.normal(size=(32, 768)).astype(np.float32); products /= np.linalg.norm(products, axis=1, keepdims=True)
        dev = products[:2].copy(); cp.save_npy(parent / "best_products.npy", products); cp.save_npy(parent / "best_dev.npy", dev)
        pool = np.tile(np.arange(12), (2, 1)); pool[:, -1] = -1
        bundle = {"root": inputs, "manifest": manifest, "pools": {s: pool for s in ("dev", "test")},
            "order": {"products": np.array(["synthetic_p"+str(i) for i in range(32)]),
                "dev": np.array(["synthetic_d0", "synthetic_d1"]), "test": np.array(["synthetic_t0", "synthetic_t1"])}}
        for split in ("dev", "test"): cp.export_scores(parent, split, bundle, dev, products, selection, ident)
        for name in ("environment.json", "benchmark.json", "budget_estimate.json"): atomic_json(parent / name, {"synthetic": 1})
        progress = {"epoch": 2, "attempted": 500, "applied": 499, "skipped": 1, "phase": "done"}
        atomic_json(parent / "progress.json", progress); cp.write_manifest(parent, progress)
        before = {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
        parent_proof, checked_products, checked_dev = validate_parent(parent, bundle)
        require(before == {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
            and parent_proof["products_sha256"] == sha(parent / "best_products.npy")); checks += 1
        del checked_products, checked_dev  # release mmap handles before Windows fixture cleanup
        original = (parent / "test_pool_scores.npz").read_bytes(); (parent / "test_pool_scores.npz").unlink()
        expect_error(lambda: validate_parent(parent, bundle)); (parent / "test_pool_scores.npz").write_bytes(original); checks += 1
        original = (parent / "best_products.npy").read_bytes(); (parent / "best_products.npy").write_bytes(original+b"tamper")
        expect_error(lambda: validate_parent(parent, bundle)); (parent / "best_products.npy").write_bytes(original); checks += 1
        changed = copy.deepcopy(selection); changed["identity"]["code_sha256"] = signature("stale")
        atomic_json(parent / "identity.json", changed["identity"]); atomic_json(parent / "selection.json", changed); cp.write_manifest(parent, progress)
        expect_error(lambda: validate_parent(parent, bundle)); checks += 1
        atomic_json(parent / "identity.json", ident); atomic_json(parent / "selection.json", selection); cp.write_manifest(parent, progress)
        wrong_order = {**bundle, "order": {**bundle["order"], "test": bundle["order"]["test"][::-1]}}
        expect_error(lambda: validate_parent(parent, wrong_order)); checks += 1
        expect_error(lambda: selected_parent({**selection, "accepted": False})); checks += 1
        expect_error(lambda: selected_parent({**selection, "selected_epoch": 2})); checks += 1
        # New experiment baseline, strict earliest ties, failure/pass-only receipt,
        # standard score metadata/padding and exact source/parent identities.
        new_ident = {"code_sha256": sha(Path(__file__)), "parent": parent_proof,
            "input_fingerprint": signature(manifest), "public_config_sha256": signature("synthetic-config"),
            "training": {"lr": 1e-5, "attempts": 500}}
        warm_sha = warmstart_receipt(run, new_ident, metrics, metrics, metrics, good, good)
        expect_error(lambda: warmstart_receipt(run, {**new_ident, "parent": {}}, metrics, metrics, metrics, good, good)); checks += 1
        failed = root / "failed"; failed.mkdir()
        expect_error(lambda: warmstart_receipt(failed, new_ident, metrics, metrics, metrics, {**good, "min_cosine": .9}, good))
        require(not (failed / "warmstart_comparison.json").exists()); checks += 1
        cp.atomic_torch(run / "best_encoder.pt", warm.state_dict())
        state = {"phase": "done", "history": [metrics, hist[1], hist[1]],
            "best": {"epoch": 1, **hist[1], "checkpoint_sha256": sha(run / "best_encoder.pt")}, "warmstart_parity_sha256": warm_sha}
        selected = selection_for(state, new_ident); require(selected["selected_epoch"] == 1 and selected["accepted"]); checks += 1
        rejected_state = {**state, "history": [metrics, metrics, metrics], "best": {"epoch": 0, **metrics, "checkpoint_sha256": sha(run / "best_encoder.pt")}}
        rejected = selection_for(rejected_state, new_ident); require(not rejected["accepted"]); checks += 1
        atomic_json(run / "selection.json", selected)
        for split in ("dev", "test"): export_scores(run, split, bundle, dev, products, selected, new_ident)
        with np.load(run / "dev_pool_scores.npz", allow_pickle=False) as d, np.load(run / "test_pool_scores.npz", allow_pickle=False) as t:
            cfg = json.loads(str(d["scoring_config_json"]))
            require(str(d["scoring_config_json"]) == str(t["scoring_config_json"])
                and str(d["checkpoint_sha256"]) == str(t["model_sha256"]) == sha(run / "best_encoder.pt")
                and cfg["parent"] == parent_proof and cfg["plan_sha256"] == PLAN_SHA and cfg["core_sha256"] == CORE_SHA
                and np.isneginf(d["scores"][:, -1]).all()); checks += 1
        expect_error(lambda: export_scores(run, "test", bundle, dev, products, rejected, new_ident)); checks += 1
        require(cp.budget_estimate([1., 2., 3.], 4600., updates=500, reserve=3600.)["accepted"]
            and not cp.budget_estimate([1., 2., 3.], 4599., updates=500, reserve=3600.)["accepted"]); checks += 1
    emit(self_test_passed=1, checks=checks, max_gradient_difference=difference)

def main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    if "-f" in values:
        i = values.index("-f"); del values[i:i+2]
    if not values or values[0].startswith("--"): values.insert(0, "run")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "self-test"))
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--extract-dir", type=Path, default=Path("/kaggle/temp/e5_dual_continue_inputs"))
    parser.add_argument("--parent-run", type=Path)
    parser.add_argument("--run-dir", type=Path, default=Path("/kaggle/working/e5_dual_continue"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800.)
    try:
        args = parser.parse_args(values)
        if args.command == "self-test": self_test(); return 0
        require(args.parent_run is not None and 0 < args.max_seconds <= 10800, 2)
        experiment(args); return 0
    except KeyboardInterrupt: emit(interrupted=1, stage=STAGE); return 130
    except Exception as error:
        code = getattr(error, "code", 1)
        if values[0] != "self-test":
            try:
                atomic_json(args.run_dir / "error.json", {"error_code": code, "stage": STAGE, "type": type(error).__name__,
                    "frames": [{"source": Path(x.filename).name, "line": x.lineno} for x in traceback.extract_tb(error.__traceback__)]})
            except Exception: pass
        emit(error_code=code, stage=STAGE); return code

if __name__ == "__main__": sys.exit(main())
