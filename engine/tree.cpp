// Windows x64 C ABI, freestanding. Python owns the pinned buffers, CUDA graph
// and stream. Driver function pointers come from the already loaded nvcuda.dll.
using I = long long;
using U = unsigned long long;
using Ptr = void*;
using Transfer = int (*)(Ptr, Ptr, unsigned long long, Ptr);
using Launch = int (*)(Ptr, Ptr);
using Sync = int (*)(Ptr);
static_assert(W == 16);

struct Candidate {
    I token;
    int parent;
    int score;
};

struct Tree {
    I *packet;
    const U *pairs;
    const int *bounds;
    const int *last, *previous;
    int parent[W], depth[W];
    Candidate queue[64];
    int used;
    void push(int node, I token, int score) {
        if (U(token)>=130560) return;
        for (int j=0; j<used; ++j) {
            Candidate &c = queue[j];
            if (c.parent == node && c.token == token) {
                int diff = c.score - score;
                if (diff < 0) diff = -diff;
                c.score = (c.score > score ? c.score : score) + (diff<12 ? 12 : diff<32 ? 6 : 0);
                return;
            }
        }
        if (used < 64) queue[used++] = {token, node, score};
    }
    // Search longest matching suffixes, back off to shorter contexts.
    // Keys are constructed in reverse order as in build_continuations.py.
    void prior(const I *history, int n, int node, int priority) {
        U keys[8], key=0;
        int m=0, parent_node=node, h=n-1;
        while (m<8 && (parent_node>=0 || h>=0)) {
            I token=parent_node>=0 ? packet[parent_node] : history[h--];
            if (parent_node>=0) parent_node=parent[parent_node];
            key=key*0x9e3779b185ebca87ULL+token+1;
            keys[m++]=key;
        }
        for (int hits=0; m && hits<2;) {
            U k=keys[--m];
            unsigned bucket=k&0x3fff;
            int lo=bounds[bucket], hi=bounds[bucket+1];
            while (lo<hi && pairs[2*lo]<k) ++lo;
            if (lo==hi || pairs[2*lo]!=k) continue;
            for (int j=lo;j<hi && pairs[2*j]==k;++j) {
                U packed=pairs[2*j+1];
                int cost=int(packed>>32)+hits*16+(m==0 ? 12 : 4);
                push(node, int(packed), priority-cost-8);
            }
            ++hits;
        }
    }
    void expand(const I *history, int n, int node, int priority) {
        prior(history,n,node,priority);
        int hits = 0;
        for (int i=last[packet[node]]; i>=0 && hits<16; i=previous[i]) {
            if (i+1>=n) continue;
            int match=1, ancestor=parent[node], h=n-1;
            while (match<12 && i>=match && (ancestor>=0 || h>=0)) {
                I token = ancestor>=0 ? packet[ancestor] : history[h--];
                if (history[i-match] != token) break;
                if (ancestor>=0) ancestor=parent[ancestor];
                ++match;
            }
            int cost = match==1 ? 49 : match==2 ? 25 : match==3 ? 18 : match==4 ? 15 : match<7 ? 9 : 4;
            push(node, history[i+1], priority-cost+10-hits*4);
            ++hits;
        }
    }
    int build(const I *history, int n, I anchor, int limit, const I *target) {
        used=0;
        const I *draft=nullptr;
        if (packet[5*W+1]>0 && limit>1) {
            int prev=packet[4*W-1+packet[5*W+1]];
            if (target[prev]==anchor) draft=target+W+prev*12;
        }
        for (int i=0; i<W; ++i) {
            packet[i]=anchor;
            packet[W+i]=n+i;  // physical KV slot
            packet[2*W+i]=n;  // logical rotary position
            packet[3*W+i]=1LL<<i;
            parent[i]=-1;
            depth[i]=0;
        }
        if (limit>1) expand(history,n,0,128);
        if (draft) for (int j=0;j<8;++j) push(0,draft[j],99-7*j);
        int proposed=0;
        for (int i=1; i<W && used; ++i) {
            int best=0;
            for (int j=1;j<used;++j) if (queue[j].score>queue[best].score) best=j;
            Candidate c=queue[best];
            queue[best]=queue[--used];
            parent[i]=c.parent;
            packet[i]=c.token;
            depth[i]=depth[c.parent]+1;
            packet[2*W+i]+=depth[i];
            packet[3*W+i]|=packet[3*W+c.parent];
            ++proposed;
            if (depth[i]+1<limit && i+1<W) expand(history,n,i,c.score-16);
            if (draft && c.parent==0 && limit>2) {
                for (int j=0;j<3;++j) if (c.token==draft[j]) {
                    for (int k=0;k<4;++k) push(i,draft[8+k],c.score-68-10*k-4*j);
                }
            }
        }
        return proposed;
    }
};

// Match the Python stop guard without constructing slices per width.
extern "C" __declspec(dllexport) int repeating(const I *tokens, int end, int available) {
    if (available > end || available < 64) return 0;
    for (int width=8; width<=128 && 4*width<=available; ++width) {
        int span = width>=16 ? 4*width : ((63+width)/width)*width;
        if (span>available) continue;
        int j=end-1;
        while (j>=end-span+width && tokens[j]==tokens[j-width]) --j;
        if (j<end-span+width) return 1;
    }
    return 0;
}

// packet[4*W:5*W] holds the previous selected path until replay finishes.
// selection[0] is the next anchor, selection[1:] the committed candidate IDs.
extern "C" __declspec(dllexport) int step(
    I *history, int n, I anchor, int limit, I *packet, I *target,
    I *selection, Ptr input, Ptr output, Ptr graph, Ptr stream,
    Transfer upload, Launch replay, Transfer download, Sync sync,
    const U *pairs, const int *bounds, int *last, int *previous, int *indexed) {
    if (U(anchor)>=130560 || *indexed>n) return -1;
    for (int i=*indexed;i<n;++i) {
        I token=history[i];
        if (U(token)>=130560) return -1;
        previous[i]=last[token];
        last[token]=i;
    }
    *indexed=n;
    Tree tree;
    tree.packet=packet;
    tree.pairs=pairs;
    tree.bounds=bounds;
    tree.last=last;
    tree.previous=previous;
    selection[W+1]=tree.build(history,n,anchor,limit,target);
    int err=upload(input,packet,(5*W+2)*sizeof(I),stream);
    if (!err) err=replay(graph,stream);
    if (!err) err=download(target,output,13*W*sizeof(I),stream);
    int status=sync(stream);
    if (err || status) return -(err?err:status);
    int count=0, node=0;
    while (node>=0 && count<limit) {
        packet[4*W+count]=node;
        history[n+count]=packet[node];
        selection[++count]=packet[node];
        selection[0]=target[node];
        int child=-1;
        for (int j=node+1;j<W;++j)
            if (tree.parent[j]==node && packet[j]==selection[0]) {child=j;break;}
        node=child;
    }
    packet[5*W]=n;
    packet[5*W+1]=count;
    return count;
}
