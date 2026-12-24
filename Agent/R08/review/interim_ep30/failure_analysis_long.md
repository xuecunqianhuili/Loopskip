# R08　Long 阶段分析

## Long 逐任务结果与运动统计

每项 50 局，任务编号从 0 起。第 10 至 20 轮改善最多的三项为任务 9（+16 局）、任务 2（+9 局）、任务 8（+9 局），合计净增 34 局。

|任务|指令|H8_ep10_N5|H8_ep15_N5|H8_ep20_N5|H8_ep30_N5|
|---|---|---|---|---|---|
|0|put both the alphabet soup and the tomato sauce in the basket|48|44|45|46|
|1|put both the cream cheese box and the butter in the basket|48|50|50|50|
|2|turn on the stove and put the moka pot on it|40|47|49|44|
|3|put the black bowl in the bottom drawer of the cabinet and close it|45|50|50|48|
|4|put the white mug on the left plate and put the yellow and white mug on the right plate|38|38|42|43|
|5|pick up the book and place it in the back compartment of the caddy|50|50|50|50|
|6|put the white mug on the plate and put the chocolate pudding to the right of the plate|43|44|43|43|
|7|put both the alphabet soup and the cream cheese box in the basket|50|49|48|48|
|8|put both moka pots on the stove|38|45|47|48|
|9|put the yellow and white mug in the microwave and close it|30|41|46|47|

从每组 500 局实际执行的前 100 步提取平移和旋转六维动作。将第 9、17、25 至 97 步与上一步的变化计入边界，其余计入块内。先逐局计算均方，再对整组等权平均。二阶和三阶差分描述抖动，夹爪切换数单列。短于 100 步时只取实际动作。

|配置|不足百步|边界均方|块内均方|二阶差分均方|三阶差分均方|平均夹爪切换数|
|---|---|---|---|---|---|---|
|H8_ep10_N5|0|0.00272551|0.000572239|0.000773798|0.00223539|1.054|
|H8_ep15_N5|0|0.00218358|0.000575283|0.000647029|0.00184912|1.084|
|H8_ep20_N5|0|0.00184223|0.000597011|0.00059227|0.00167729|1.184|
|H8_ep30_N5|0|0.00166193|0.000606529|0.000569895|0.00160423|1.2|

这些统计包含成功和失败局。动作幅度和路径长度都会影响均方值，无法据此确定失败原因。
