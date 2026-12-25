import cv2 as cv
import pywt,numpy as np
from scipy.spatial.distance import cdist
cv.setNumThreads(1)

def scale(a):
    return cv.normalize(a,None,0,255,cv.NORM_MINMAX,dtype=cv.CV_8U)

def features(raw,visual=False):
    h,w=raw.shape
    g=cv.GaussianBlur(raw,(3,3),0)
    ink=cv.threshold(g,0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)[1]
    x,y,b,c=cv.boundingRect(ink)
    if min(h,w)<40 or g.std()<5 or b<24 or c<10 or ink.mean()<.22 or ink.mean()>145:
        return None
    norm=cv.resize(ink[y:y+c,x:x+b],(128,48),interpolation=cv.INTER_AREA)
    from skimage.morphology import skeletonize
    sk=np.uint8(skeletonize(norm>80))*255
    degree=cv.filter2D(np.float32(sk>0),-1,np.ones((3,3)))-1
    coords=np.argwhere(sk>0)
    if len(coords)<12:return None
    special=coords[degree[sk>0]!=2]
    ids=np.unique(np.concatenate([special[:24],coords[np.linspace(0,len(coords)-1,40,dtype=int)]]),axis=0)[:48]
    nodes=np.zeros((48,5),np.float32)
    adjacency=np.eye(48,dtype=np.float32)
    d=cdist(ids,ids)
    size=len(ids)
    deg=degree[tuple(ids.T)]
    nodes[:size]=np.column_stack((ids/[48,128],deg/8,deg==1,deg>2))
    adjacency[:size,:size]=np.where(d<13,np.exp(-d/10),0)
    r=raw[max(0,h//2-512):h//2+512,max(0,w//2-512):w//2+512].astype('float32')
    fft=np.log1p(abs(np.fft.fftshift(np.fft.fft2(r-r.mean()))))
    ll,(lh,hl,hh)=pywt.dwt2(r,'haar')
    residual=cv.filter2D(r,-1,np.float32([[-1,2,-1],[2,-4,2],[-1,2,-1]])/4)
    grad=cv.magnitude(cv.Sobel(r,-1,1,0),cv.Sobel(r,-1,0,1))
    f=[fft.mean(),fft.std(),fft[:4,:4].max(),np.abs(hh).mean(),lh.std(),hl.std(),
       np.median(abs(residual)),residual.std(),grad.mean(),np.mean(grad>80),
       cv.blur(abs(residual),(7,7)).std(),r[r<220].std() if (r<220).any() else 0]
    stats=[norm.mean()/255,len(coords)/500,len(special)/100,np.mean(deg==1),b/c]
    images={}
    if visual:
        graph=cv.cvtColor(sk,cv.COLOR_GRAY2BGR)
        for i,j in np.argwhere(np.triu(adjacency,1)>0):
            cv.line(graph,ids[i][::-1],ids[j][::-1],(178,105,50))
        for p in ids:cv.circle(graph,p[::-1],1,(80,190,255),-1)
        images={'Normalized':norm,'Skeleton':sk,'Stroke graph':graph,'FFT':scale(fft),
         'Haar wavelets':np.block([[scale(ll),scale(lh)],[scale(hl),scale(hh)]]),
         'SRM residual':scale(abs(residual)),'Local response':cv.applyColorMap(scale(cv.blur(abs(residual),(9,9))),cv.COLORMAP_INFERNO)}
    return (norm[None]/255,nodes,adjacency,np.array(f),np.array(stats)),images
