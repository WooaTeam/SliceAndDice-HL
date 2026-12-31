import numpy as p
A,P,C,S,X,I,G,N=p.array,p.ptp,p.clip,p.sqrt,p.cross,p.isfinite,p.sign,p.linalg.norm
E,W,H,U=p.linalg.eigh,lambda x:N(x,None,-1),lambda x:x.min()+x.max(),lambda n:n/max(N(n),1e-9)
c,s=p.cos(a:=p.linspace(-.45,.45,91))[:,None],p.sin(a)[:,None]
def tilt(n,b,q,w,l,y,g):
 x=p.hypot(1.3,5.7*((c*(u:=X(n,b))-s*n)@((m:=X(b,q))/W(m).clip(1e-9)[:,None]).T))
 z=p.log1p(((w*(d:=W(q))-x)/.6)**2)@(S(g)*p.minimum(1,l*d/18)**2/(1+(y/4)**2))+.5*(a/.32)**2
 return p.cos(t:=(w:=p.exp(-2.5*(z-z.min())))@a/w.sum())*n+p.sin(t)*u
def infer(packet,*,fit_roll=True,adaptive_fusion=True,use_portion=True):
 o,f=(v:=p.asarray((D:=packet)['vertices'],float)).mean(0),D.get('faces')
 if f is not None:
  (x,y,z),i,j=(v-o)[f].transpose(1,0,2),f.ravel(),f[:,[1,2,0]].ravel()
  if abs((w:=p.einsum('ij,ij->i',x,X(y,z))).sum())>1e-9:o+=w@(x+y+z)/(4*w.sum())
 o[2],R=H(v[:,2])/2,tilt if fit_roll else lambda n,*_:n
 B,J,H0=max(40.,W(V:=v-o).max()),lambda n,d:(h:=V@n).min()-5<d<h.max()+5,P(V[:,2])
 def F(n,d,u):
  if not(h:=V@n-d).min()<0<h.max()or f is not None and not(k:=(h[i]<0)&(h[j]>=0)).any():return
  q=V if f is None else V[b:=i[k]]+(V[t:=j[k]]-V[b])*(h[b]/(h[b]-h[t]))[:,None]
  b,t,y=q@(x:=U(g if N(g:=X(u,n))>=1e-9 else X([1.,0,0],n))),q@(z:=X(n,x)),q@u
  return d*n+(H(b)*x+H(t)*z)/2,y.max(),y.min(),P(h)/max(1.,S(P(b)*P(t)))
 Z=lambda x:A([*(n:=x[:3]),C(x[3]-n@o,(g:=V@n).min()+(m:=min(2.,.1*P(g))),g.max()-m)+n@o])
 def fuse(L):
  (x,w),D=map(A,zip(*L)),lambda z:((y[:,None]+z)**2).sum(2)
  h=1/(1+p.minimum(D(-(y:=x*[25,25,25,1])),D(y))/100)
  v=(w*h[k:=(h@w).argmax()]*p.where(x[:,:3]@x[k,:3]>=0,1.,-1.))@x
  return A([*(n:=(v:=v/N(v[:3]))[:3]),v[3]+n@o])
 t,Q,T,g,q=A(D['times']),(m:=A(D['motion']))[:,:3,:3],m[:,:3,3],D['hand'],A(D['scores'])
 O,Y,Z0,L=[],[],[],D['usable']&(D.get('exposure',-1)<0)&(q>0)
 for k in p.flatnonzero(t<0):
  u,a,h=(r:=Q[k])[:,2],g[k]-(b:=r.T@(o-T[k])),.85*(V@r[:,2]).max()
  if not(_:=[(x,q[k,j],v)for j in p.flatnonzero(L[k])if I(x:=D['centers'][k,j]-b).all()
      and len(v:=(v:=D['rays'][k,j])[I(v).all(1)].astype(float))>=8]):continue
  (b0,w0),(z,m)=map(A,zip(*(t[:2]for t in _))),E(A([v.T@v/len(v)for _,_,v in _]))
  M,e0,(s0,l0)=m[:,:,0],A([x@v for x,v in zip(m[:,:,0],b0)]),S(z[:,:2].clip(0)).T
  for n,x,y,d,w,s,l,f0 in zip(M,b0,m[:,:,2],e0,w0,s0,l0,X([0,0,1],M)):
   if (j0:=N(n[:2]))<.4 or l*(b:=N(x))<1:continue
   w=float(w)*j0**5*min(l*b/22,1)**2/((1+(s*b/6)**2)*(1+(N(x-(x@y)*y)/(B+20))**4))
   z=-C((a[2]-h)/max(50.,N(a[:2])),-.4,.4)*G(a@(f0/j0))if I(a).all()else-.15*G(x@(f0/j0))
   n0=S(1-(y:=n[2]*z/j0)*y)*A([*n[:2]/j0,0.])-y*(f0/j0)
   if not J(r@n0,e:=(d-h*n[2])/(n0@n))or(w:=w/(1+(e/B)**4))<.01:continue
   if(y:=1/(1+(1.6/b1[3])**4)if(b1:=F(r@n0,e,u))else 0.)>.01:
    v=(v:=A([*(r.T@b1[0])[:2],b1[1]+7]))+n0*((d-n@v)/(n@n0))
    b1=R(n0,U(A([-n0[1],n0[0],-z])),(v-x)[None],s,l,0.,1.)
    n0,e=(v0:=(1-y)*n0+y*b1)/N(v0),((1-y)*e+y*(b1@v))/N(v0)
   if J(r@n0,e):O.append(([*r@n0,e],w*p.exp(t[k]/(1-.8*y))))
  if(u1:=((y:=l0*W(b0))>=4)&(s0<.85*l0)).sum()<2:continue
  (x,y),d,q1=p.triu_indices(len(n:=M[u1]),1),e0[u1],w0[u1]*(1-s0[u1]/l0[u1])*p.minimum(y[u1]/15,1)
  z=(z:=X(n[x],n[y]))/(h:=W(z)).clip(1e-9)[:,None]
  x,y,z,h=x[K:=(h>.15)&(abs(z[:,2])<.75)],y[K],z[K],h[K]
  v=p.linalg.solve(p.stack([n[x],n[y],z],1),p.c_[d[x],d[y],x*0][:,:,None])[:,:,0]
  c=(1/(1+((y:=p.hypot(v@n.T-d,45*(z@n.T)))/6)**2))@q1
  for w,x,b in((l,z[l],v[l])for l in p.argsort(-(c*S(h)/(1+(W(v)/B)**2)))):
   if not(F1:=F(r@(l1:=A([x[1],-x[0],0.])/N(l:=x[:2])),l1@b,u)):continue
   if(e:=(b:=b+(l@((r.T@F1[0])[:2]-b[:2])/(l@l))*x)[2]-F1[1])>35 or b[2]<F1[2]-5:continue
   if(_:=V@(r@(l1:=R(l1,x,b-b0[u1],s0[u1],l0[u1],y[w],q1)))).min()<b@l1<_.max():
    Y.append(([*r@l1,b@l1],c[w]*S(h[w])/(1+(max(0,e-10)/15)**2)*p.exp(t[k]/.18)))
    Z0.append(((y[w]<4).sum()>=3)*C((12-e)/12,0,1)*min(1,h[w]/.9))
    break
 J0=dict(stereo_frames=len(Y),fallback=not(O or Y),aspect=None,stereo_weight=0.)
 if not O:
  if Y:return Z(fuse(Y)),dict(J0,stereo_weight=1.)
  (x,y),m=E(V[:,:2].T@V[:,:2])
  if y<2*x and(a:=[d@g+b-o for d,g,b,i0 in zip(Q,g,T,t)if i0<0 and I(g).all()]):
   if(d:=p.hypot(*(v:=p.median(a,0)[:2])))>20:m[:,-1]=A([-v[1],v[0]])/d
  elif y<2*x and p.isclose(x,y):m[:,-1]=[1.,0.]
  return Z(A([*(n:=A([*m[:,-1],0.])),n@o])),J0
 b=(F0:=lambda x:b[3]if(b:=F(x[:3],x[3]-o@x[:3],A([0.,0,1])))else 1.)(x:=Z(fuse(O)))
 if Y:b=(b+(k:=sum(w:=[a for _,a in Y])/sum(p.exp(t[t<0]/.18)))*F0(y:=fuse(Y)))/(1+k)
 J0['aspect'],h,n,d,t,m=float(b),(b/1.6)**4,x[:3],x[3]-x[:3]@o,P(q:=V@x[:3]),H(q)/2
 if use_portion:
  b,u=min(t/2,max(P(V@U(A([-n[1],n[0],0.]))),H0)/3),(d-m)/max(.08*t,1.)
  if f is not None:
   (i,j,v)=V[f].transpose(1,0,2)
   u-=20*((z:=W(q:=X(j-i,v-i)))@((abs(q@n)/z.clip(1e-9))**12*G((i+j+v)@n/3-m))/max(z.sum(),1e-9))
  v=.75*(1/(1+h))*(d1:=m+p.tanh(u)*(t/2-b)-d)/(1+(d1/C(b/2,1.,10.))**2)
  x=A([*(n:=n+[0.,0.,v/max(40.,H0)]),d+v+n@o])/N(n)
 if not Y:return Z(x),J0
 q=J0['stereo_weight']=1-(1-p.average(Z0,weights=w)*min(1.,k))/(1+(k*h if adaptive_fusion else k))
 return Z((v:=q*y+(1-q)*(-x if y[:3]@x[:3]<0 else x))/N(v[:3])),J0
def predict(packet):return infer(packet)[0]
