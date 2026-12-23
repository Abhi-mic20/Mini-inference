import torch



def sample(logits,temperature=1.0,top_p=1.0):
    if temperature==0:
        return logits.argmax(dim=1,keepdim=True)
    
    logits= logits.float()/temperature


    if top_p < 1.0:
        sorted_logits,sorted_idx=torch.sort(logits,descending=True,dim=1)
        probs=torch.softmax(sorted_logits,dim=1)
        cumsum=torch.cumsum(probs,dim=1)

        remove=cumsum-probs>top_p
        sorted_logits[remove]=float('-inf')

        logits=torch.empty_like(logits).scatter(1,sorted_idx,sorted_logits)

    probs=torch.softmax(logits,dim=1)
    return torch.multinomial(probs,num_samples=1)


if __name__=="__main__":
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])

    assert sample(logits,temperature=0).item()==0

    assert all(sample(logits,1,top_p=1e-6).item()==0 for _ in range(100))


    draws = torch.cat([sample(logits, 1.0, top_p=0.8) for _ in range(10_000)])
    print("frequencies:", torch.bincount(draws.flatten(), minlength=4) / 10_000)
    print("all tests passed")




    