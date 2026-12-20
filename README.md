# Project-Corpus
这几周时间里，Corpus先从一台数年前的轻薄本开始，部署了第一个本地模型——ringmini2，完整权重近10GiB。随后将其部署至2c2g的服务器上，通过无损优化使其从0.19t/s涨到2.9t/s
然后回到我的轻薄本，挑战qwen4-UD-Q4_K_M。成功证实了Q8量化的PLE放到普通u盘里的可行性，也成功无损优化到了5.4t/s的峰值。紧接着在8c32g共享盘云服务器上的263轮测试，证实了受限设备上ssd的重要性、证实了普通设备纯cpu推理qwen-Q4达到两位数的可行性、一定程度证实了Corpus的研究价值。
B03于我个人也是一份激励——我仅是一名非科班出身的学生，希望为一个世代的发展做出些许贡献。很高兴能看到Corpus实验达到了我预估的目标

但犹能看到，社区内对于cpu推理/权重卸载至内存等仍留有很强的刻板而悲观的印象——原谅我这么说。但作为一定程度上证明权重卸载至ssd中可行性的半个研究者，看到这些心情有些复杂

在介绍Corpus的目标前，我想聊一下个人对端侧部署的看法。
绕不开的问题是：“我有部署这些硬件的资金，为什么不去订阅几年甚至十年的token plan？”
是啊，端侧部署圈似乎人手一张5090、mac、spark，B300也不罕见——但这不应该是本地部署的入场券吧？Strate之类的引擎，已经在做更低端显卡的优化与适配并取得了显著成果
回到上面的问题，本地部署的qwen4能做什么？可能是我孤陋寡闻，但我还未看到有人纯拿qwen4做过中大...或者说较复杂的项目，从未看到
这不难理解，端侧模型本身就不应做这些——这应该是体量更大的模型的工作，至少短期内还不属于端侧模型
那端侧模型的价值在于？
个人助手
它完美符合”个人“的条件，也胜任”助手“的工作——类似muse
它有能力帮我们处理日常中大部分事情，处理不了的也可以转交/协调云端模型解决。既然如此在成本面前输出速度是可以妥协很多的，日常事务不需要它几百几千的t/s
所以，需要一个更激进更极限的研究，去探索更极端硬件上的部署情况
Corpus业已证明，近似SATA ssd+13GiB的条件下就可以达到两位数速度的输出——UD-Q4_K_M + Q8_0 PLE
下一步会探索有损优化的极限。未来，会尝试在移动设备上部署真正个人且有能力的助手

以上

项目作者




Over these past few weeks, Corpus started on an ageing ultrabook, where I deployed my first local model — Ring-mini-2.0, weighing in at nearly 10 GiB in full. From there, I moved it onto a modest 2-core, 2 GB server and pushed it from 0.19 t/s up to 2.9 t/s through purely lossless optimisation.

Then I came back to the same ultrabook to take on Qwen4-35B-A3B (UD-Q4_K_M). It proved entirely viable to place the Q8-quantised PLE table on an ordinary USB flash drive, and lossless optimisations alone took decoding to a peak of 5.4 t/s. Immediately afterwards, 263 runs on an 8-core, 32 GB shared-storage cloud server underscored just how much SSD bandwidth matters on constrained hardware, demonstrated that double-digit pure-CPU inference on Qwen4 (UD-Q4_K_M) is well within reach on ordinary machines, and — to a fair degree — validated the research value of Corpus.

B03 has been rather encouraging on a personal note as well. I am simply a student with no formal computer science background, hoping to contribute some small piece to the progress of a generation. Seeing the Corpus experiments land right where I had estimated is genuinely rewarding.

Yet — forgive me for saying so — the community still holds a rather entrenched, pessimistic view of CPU inference and offloading weights to RAM. Speaking as something of a half-researcher who has just shown that even offloading weights to an SSD can work in practice, it leaves me with mixed feelings.

Before laying out the goals of Corpus, I would like to share my own take on edge deployment.

There is an unavoidable question: "If I have the money to buy all that hardware, why wouldn't I just subscribe to a few years — or even a decade — of cloud token plans instead?"

Quite. Around the local-deployment crowd, everyone seems to have an RTX 5090, a Mac, or a Spark — even a B300 is hardly unheard of. Surely that ought not to be the price of admission for running models locally? Engines like Strata are already doing remarkable work optimising and adapting for far more modest GPUs.

Back to the question: what can a locally hosted Qwen4 actually do? Perhaps I am simply out of the loop, yet I have never once seen anyone build a medium-to-large — or even moderately complex — project purely with Qwen4. Not once.

And fair enough — edge models were never meant for that sort of heavy lifting. That belongs to far larger models, at least for the foreseeable future.

So where does the value of an edge model lie?

A personal assistant.

It fits the "personal" part to a tee, and it is more than capable of being an "assistant" — something along the lines of Muse. It can handle most of our day-to-day matters on its own, and hand off or coordinate with cloud models whenever something goes beyond its reach. Seen in that light, we can afford to compromise a great deal on output speed for the sake of cost — everyday tasks hardly call for hundreds or thousands of tokens per second.

Which is precisely why we need a bolder, more extreme line of research — one that explores how far deployment can be pushed on genuinely constrained hardware.

Corpus has already demonstrated that roughly SATA-SSD speeds paired with 13 GiB of RAM are enough to reach double-digit output speeds on UD-Q4_K_M + Q8_0 PLE. Next, I will explore the limits of lossy optimisation. Further down the road, I hope to bring a genuinely personal — and genuinely capable — assistant to mobile devices.

That is all for now.
— The Author
