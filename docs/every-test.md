Every Test We Ran

Our best model, Mask R-CNN on a zoomed view fine-tuned on the hand traces, scores 0.68 IoU / 0.81 Dice against the expert it did not learn from, just under the two experts' agreement with each other (IoU 0.70 / Dice 0.82). Every test we ran is listed below with its numbers. As of 30 November 2026.

How to read the tables

Every score is the median over the test rats of the 3D overlap with an expert's hand trace, given as IoU and Dice in separate columns, IoU first. Where a cell shows a range, it covers 3 training seeds or 2 random rat subsets. No model saw its test rats in training.

- **Expert 1 and expert 2:** the two NUDZ experts who hand-traced the test rats independently. How well they agree with each other is the realistic ceiling.

- **Fair score:** a model fine-tuned on one expert's traces is fairly scored only against the other expert. Those cells are in bold.

- **Box models** only draw a rectangle, so they are scored as a filled box. Compare them with the atlas scored as a box, not with outline models.

- **Slices found:** slices containing the hypothalamus where the model drew something. **False alarms:** slices without it where the model drew something anyway.

- **Noise rule:** rerunning the same model moves scores by up to 0.007, so a change counts only if it gains more than 0.01 against both experts.

- The test set grew from 9 rats (rounds 1–5) to 14 rats (rounds 6–9), so the two tables are not directly comparable.

Rounds 1–5: 9 test rats, models trained on atlas labels

Very different outline models all land between about 0.53 and 0.66 IoU; the zoom step and the vote of 5 are the only clear gains. Test rats 1 and 3–10.

<table style="width:90%;">
<colgroup>
<col style="width: 29%" />
<col style="width: 5%" />
<col style="width: 5%" />
<col style="width: 5%" />
<col style="width: 5%" />
<col style="width: 7%" />
<col style="width: 7%" />
<col style="width: 23%" />
</colgroup>
<thead>
<tr>
<th><strong>Test</strong></th>
<th><strong>vs expert 1: IoU</strong></th>
<th><strong>vs expert 1: Dice</strong></th>
<th><strong>vs expert 2: IoU</strong></th>
<th><strong>vs expert 2: Dice</strong></th>
<th><strong>Slices found (of 45)</strong></th>
<th><strong>False alarms (of 63)</strong></th>
<th><strong>What it showed</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="8"><strong>Reference</strong></td>
</tr>
<tr>
<td>Expert 2's traces vs expert 1 (human vs human)</td>
<td>0.70</td>
<td>0.82</td>
<td>—</td>
<td>—</td>
<td>44</td>
<td>1</td>
<td>The realistic ceiling</td>
</tr>
<tr>
<td colspan="8"><strong>Atlas methods (no training)</strong></td>
</tr>
<tr>
<td>Waxholm atlas, rigid (Charley's method)</td>
<td>0.60</td>
<td>0.75</td>
<td>0.65</td>
<td>0.79</td>
<td>41</td>
<td>0</td>
<td>Baseline; also the source of the training labels</td>
</tr>
<tr>
<td>Waxholm atlas, rigid, scored as a box</td>
<td>0.48</td>
<td>0.64</td>
<td>0.53</td>
<td>0.69</td>
<td>41</td>
<td>0</td>
<td>The fair comparison for box models</td>
</tr>
<tr>
<td>Waxholm atlas, deformable, setting a</td>
<td>0.53</td>
<td>0.69</td>
<td>0.48</td>
<td>0.64</td>
<td>44</td>
<td>0</td>
<td>Worse than rigid</td>
</tr>
<tr>
<td>Waxholm atlas, deformable, setting b</td>
<td>0.59</td>
<td>0.74</td>
<td>0.61</td>
<td>0.76</td>
<td>42</td>
<td>0</td>
<td>No gain over rigid</td>
</tr>
<tr>
<td>Waxholm atlas, deformable, setting c</td>
<td>0.60</td>
<td>0.75</td>
<td>0.63</td>
<td>0.77</td>
<td>41</td>
<td>0</td>
<td>No gain over rigid</td>
</tr>
<tr>
<td>SIGMA atlas, plain</td>
<td>0.47</td>
<td>0.64</td>
<td>0.51</td>
<td>0.67</td>
<td>37</td>
<td>4</td>
<td>SIGMA's hypothalamus label is smaller and shifted back</td>
</tr>
<tr>
<td>SIGMA atlas, mask</td>
<td>0.46</td>
<td>0.63</td>
<td>0.50</td>
<td>0.66</td>
<td>31</td>
<td>6</td>
<td></td>
</tr>
<tr>
<td>SIGMA atlas, Waxholm start</td>
<td>0.54</td>
<td>0.70</td>
<td>0.54</td>
<td>0.70</td>
<td>38</td>
<td>3</td>
<td>Best SIGMA variant, still below Waxholm</td>
</tr>
<tr>
<td>SIGMA atlas, Waxholm start + refine</td>
<td>0.52</td>
<td>0.68</td>
<td>0.38</td>
<td>0.55</td>
<td>33</td>
<td>6</td>
<td></td>
</tr>
<tr>
<td colspan="8"><strong>R-CNN family (boxes, trained on atlas labels)</strong></td>
</tr>
<tr>
<td>R-CNN</td>
<td>0.14</td>
<td>0.25</td>
<td>0.12</td>
<td>0.21</td>
<td>11</td>
<td>8</td>
<td>Selective Search rarely proposes the hypothalamus</td>
</tr>
<tr>
<td>Fast R-CNN</td>
<td>0.00</td>
<td>0.00</td>
<td>0.00</td>
<td>0.00</td>
<td>5</td>
<td>0</td>
<td>Same proposal problem; learned to say nothing</td>
</tr>
<tr>
<td>Faster R-CNN</td>
<td>0.48</td>
<td>0.65</td>
<td>0.52</td>
<td>0.69</td>
<td>39</td>
<td>0</td>
<td>Learned proposals fix detection</td>
</tr>
<tr>
<td>R-FCN</td>
<td>0.45</td>
<td>0.62</td>
<td>0.48</td>
<td>0.65</td>
<td>37</td>
<td>1</td>
<td></td>
</tr>
<tr>
<td>Cascade R-CNN</td>
<td>0.48</td>
<td>0.65</td>
<td>0.56</td>
<td>0.72</td>
<td>35</td>
<td>0</td>
<td>Tightest boxes, misses thin end slices</td>
</tr>
<tr>
<td colspan="8"><strong>Outline models (trained on atlas labels)</strong></td>
</tr>
<tr>
<td>Mask R-CNN</td>
<td>0.59</td>
<td>0.74</td>
<td>0.57</td>
<td>0.73</td>
<td>38</td>
<td>0</td>
<td>First outline model; level with the atlas</td>
</tr>
<tr>
<td>Mask R-CNN + augmentation</td>
<td>0.56</td>
<td>0.72</td>
<td>0.58</td>
<td>0.73</td>
<td>44</td>
<td>5</td>
<td>Finds more end slices, more false alarms</td>
</tr>
<tr>
<td>Mask R-CNN + neighbour slices (2.5D)</td>
<td>0.53</td>
<td>0.69</td>
<td>0.56</td>
<td>0.72</td>
<td>41</td>
<td>2</td>
<td></td>
</tr>
<tr>
<td>Mask R-CNN + neighbour slices + augmentation</td>
<td>0.55</td>
<td>0.71</td>
<td>0.57</td>
<td>0.72</td>
<td>45</td>
<td>8</td>
<td></td>
</tr>
<tr>
<td>Cascade Mask R-CNN</td>
<td>0.54</td>
<td>0.70</td>
<td>0.52</td>
<td>0.69</td>
<td>37</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Cascade Mask R-CNN + ASPP</td>
<td>0.53</td>
<td>0.69</td>
<td>0.53</td>
<td>0.69</td>
<td>36</td>
<td>0</td>
<td>Edge- and context-focused heads: no gain</td>
</tr>
<tr>
<td>Cascade Mask R-CNN + edge loss</td>
<td>0.54</td>
<td>0.70</td>
<td>0.57</td>
<td>0.73</td>
<td>33</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Cascade Mask R-CNN + gated edge branch</td>
<td>0.57</td>
<td>0.72</td>
<td>0.56</td>
<td>0.72</td>
<td>36</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Mesh R-CNN (3D shape from one slice)</td>
<td>0.62</td>
<td>0.76</td>
<td>0.60</td>
<td>0.75</td>
<td>45</td>
<td>1</td>
<td>Finds every slice</td>
</tr>
<tr>
<td>3D U-Net</td>
<td>0.57</td>
<td>0.72</td>
<td>0.57</td>
<td>0.72</td>
<td>43</td>
<td>1</td>
<td></td>
</tr>
<tr>
<td>3D U-Net + augmentation</td>
<td>0.59</td>
<td>0.75</td>
<td>0.62</td>
<td>0.76</td>
<td>39</td>
<td>1</td>
<td></td>
</tr>
<tr>
<td>3D U-Net + augmentation + mirror pass</td>
<td>0.60</td>
<td>0.75</td>
<td>0.62</td>
<td>0.77</td>
<td>39</td>
<td>1</td>
<td></td>
</tr>
<tr>
<td colspan="8"><strong>Zoomed Mask R-CNN (find the box first, then outline a close-up)</strong></td>
</tr>
<tr>
<td>Zoom</td>
<td>0.63</td>
<td>0.78</td>
<td>0.59</td>
<td>0.74</td>
<td>39</td>
<td>0</td>
<td>Best single atlas-trained model</td>
</tr>
<tr>
<td>Zoom + mirror pass</td>
<td>0.64</td>
<td>0.78</td>
<td>0.61</td>
<td>0.75</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + augmentation</td>
<td>0.60</td>
<td>0.75</td>
<td>0.61</td>
<td>0.75</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + augmentation + mirror pass</td>
<td>0.61</td>
<td>0.76</td>
<td>0.61</td>
<td>0.76</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + ASPP</td>
<td>0.62</td>
<td>0.76</td>
<td>0.60</td>
<td>0.75</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + edge loss</td>
<td>0.60</td>
<td>0.75</td>
<td>0.57</td>
<td>0.72</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + gated edge branch</td>
<td>0.61</td>
<td>0.76</td>
<td>0.60</td>
<td>0.75</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + neighbour slices (2.5D)</td>
<td>0.59</td>
<td>0.74</td>
<td>0.60</td>
<td>0.75</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td colspan="8"><strong>Ensemble</strong></td>
</tr>
<tr>
<td>Vote of 5 models (3 needed)</td>
<td>0.66</td>
<td>0.79</td>
<td>0.67</td>
<td>0.80</td>
<td>40</td>
<td>0</td>
<td>Best of rounds 1–5</td>
</tr>
<tr>
<td>Vote of 5 + mirror pass</td>
<td>0.66</td>
<td>0.80</td>
<td>0.65</td>
<td>0.79</td>
<td>40</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td colspan="8"><strong>Learning curve: zoom trained on fewer atlas-labelled rats (2 random subsets each)</strong></td>
</tr>
<tr>
<td>13 training rats</td>
<td>0.52–0.55</td>
<td>0.68–0.71</td>
<td>0.55–0.56</td>
<td>0.71–0.72</td>
<td>32–36</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>26 training rats</td>
<td>0.56–0.60</td>
<td>0.72–0.75</td>
<td>0.55–0.65</td>
<td>0.71–0.79</td>
<td>37–39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>40 training rats</td>
<td>0.61–0.62</td>
<td>0.76–0.77</td>
<td>0.61</td>
<td>0.76</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>53 training rats (all)</td>
<td>0.63</td>
<td>0.78</td>
<td>0.59</td>
<td>0.74</td>
<td>39</td>
<td>0</td>
<td>Gains slow with each step: +0.05, +0.03, +0.02 IoU</td>
</tr>
<tr>
<td colspan="8"><strong>First look at hand traces (9 rats, 3 groups of 3; replaced by the 14-rat runs)</strong></td>
</tr>
<tr>
<td>Zoom fine-tuned on expert 1's traces</td>
<td>0.68</td>
<td>0.81</td>
<td><strong>0.68</strong></td>
<td><strong>0.81</strong></td>
<td>38</td>
<td>0</td>
<td>The one big jump</td>
</tr>
<tr>
<td>Zoom fine-tuned on expert 2's traces</td>
<td><strong>0.69</strong></td>
<td><strong>0.81</strong></td>
<td>0.73</td>
<td>0.84</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + ASPP fine-tuned on expert 1's traces</td>
<td>0.67</td>
<td>0.81</td>
<td><strong>0.69</strong></td>
<td><strong>0.81</strong></td>
<td>37</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + ASPP fine-tuned on expert 2's traces</td>
<td><strong>0.68</strong></td>
<td><strong>0.81</strong></td>
<td>0.70</td>
<td>0.82</td>
<td>39</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + neighbours fine-tuned on expert 1's traces</td>
<td>0.66</td>
<td>0.80</td>
<td><strong>0.70</strong></td>
<td><strong>0.82</strong></td>
<td>38</td>
<td>0</td>
<td></td>
</tr>
<tr>
<td>Zoom + neighbours fine-tuned on expert 2's traces</td>
<td><strong>0.68</strong></td>
<td><strong>0.81</strong></td>
<td>0.71</td>
<td>0.83</td>
<td>38</td>
<td>0</td>
<td></td>
</tr>
</tbody>
</table>

Rounds 6–9: 14 test rats, models fine-tuned on hand traces

Fine-tuning on the hand traces gave the one big jump (IoU 0.55 to 0.68, Dice 0.71 to 0.81); every change after it stays within noise. Test rats 1, 3–10, 15, 25, 35, 100 and 125, each scored by a model trained on the other two rat groups. "Both experts' agreement" is the area both experts traced; it contains part of the expert each model learned from, so it is a consensus score, not a held-out one.

<table style="width:90%;">
<colgroup>
<col style="width: 24%" />
<col style="width: 5%" />
<col style="width: 5%" />
<col style="width: 5%" />
<col style="width: 5%" />
<col style="width: 6%" />
<col style="width: 6%" />
<col style="width: 6%" />
<col style="width: 6%" />
<col style="width: 18%" />
</colgroup>
<thead>
<tr>
<th><strong>Test</strong></th>
<th><strong>vs expert 1: IoU</strong></th>
<th><strong>vs expert 1: Dice</strong></th>
<th><strong>vs expert 2: IoU</strong></th>
<th><strong>vs expert 2: Dice</strong></th>
<th><strong>vs both experts' agreement: IoU</strong></th>
<th><strong>vs both experts' agreement: Dice</strong></th>
<th><strong>Slices found (of 69)</strong></th>
<th><strong>False alarms (of 99)</strong></th>
<th><strong>What it showed</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="10"><strong>Reference</strong></td>
</tr>
<tr>
<td>Expert 2's traces vs expert 1 (human vs human)</td>
<td>0.70</td>
<td>0.82</td>
<td>—</td>
<td>—</td>
<td>—</td>
<td>—</td>
<td>68</td>
<td>0</td>
<td>The realistic ceiling</td>
</tr>
<tr>
<td colspan="10"><strong>Before fine-tuning (trained on atlas labels)</strong></td>
</tr>
<tr>
<td>Waxholm atlas, rigid</td>
<td>0.55</td>
<td>0.71</td>
<td>0.58</td>
<td>0.74</td>
<td>0.57</td>
<td>0.72</td>
<td>62</td>
<td>1</td>
<td></td>
</tr>
<tr>
<td>Waxholm atlas, scored as a box</td>
<td>0.47</td>
<td>0.64</td>
<td>0.52</td>
<td>0.68</td>
<td>0.44</td>
<td>0.61</td>
<td>62</td>
<td>1</td>
<td></td>
</tr>
<tr>
<td>Faster R-CNN (box)</td>
<td>0.48</td>
<td>0.65</td>
<td>0.50</td>
<td>0.67</td>
<td>0.45</td>
<td>0.62</td>
<td>64</td>
<td>3</td>
<td>Finds the box for the zoom models</td>
</tr>
<tr>
<td>Zoom</td>
<td>0.55</td>
<td>0.71</td>
<td>0.54</td>
<td>0.70</td>
<td>0.53</td>
<td>0.69</td>
<td>64</td>
<td>3</td>
<td>Starting point for fine-tuning</td>
</tr>
<tr>
<td>Zoom + neighbour slices (2.5D)</td>
<td>0.58</td>
<td>0.73</td>
<td>0.57</td>
<td>0.73</td>
<td>0.55</td>
<td>0.71</td>
<td>64</td>
<td>3</td>
<td></td>
</tr>
<tr>
<td colspan="10"><strong>Zoom fine-tuned on hand traces (3 rat groups; ranges = 3 training seeds)</strong></td>
</tr>
<tr>
<td>Fine-tuned on expert 1</td>
<td>0.68</td>
<td>0.81</td>
<td><strong>0.68</strong></td>
<td><strong>0.81</strong></td>
<td>0.65–0.67</td>
<td>0.79–0.80</td>
<td>61–62</td>
<td>2</td>
<td>Our best model</td>
</tr>
<tr>
<td>Fine-tuned on expert 2</td>
<td><strong>0.67–0.68</strong></td>
<td><strong>0.80–0.81</strong></td>
<td>0.69–0.70</td>
<td>0.82–0.83</td>
<td>0.63–0.66</td>
<td>0.78–0.79</td>
<td>61</td>
<td>2</td>
<td>Same level from the other direction</td>
</tr>
<tr>
<td>Fine-tuned on both experts</td>
<td>0.67–0.68</td>
<td>0.80–0.81</td>
<td>0.69–0.70</td>
<td>0.82–0.83</td>
<td>0.65–0.66</td>
<td>0.79–0.80</td>
<td>61–62</td>
<td>2</td>
<td>Saw both experts, so no held-out score</td>
</tr>
<tr>
<td>Fine-tuned + warp augmentation, expert 1</td>
<td>0.67</td>
<td>0.80</td>
<td><strong>0.69</strong></td>
<td><strong>0.82</strong></td>
<td>0.67</td>
<td>0.80</td>
<td>61</td>
<td>2</td>
<td>Within noise</td>
</tr>
<tr>
<td>Fine-tuned + warp augmentation, expert 2</td>
<td><strong>0.67</strong></td>
<td><strong>0.80</strong></td>
<td>0.70</td>
<td>0.82</td>
<td>0.68</td>
<td>0.81</td>
<td>63</td>
<td>2</td>
<td>Within noise</td>
</tr>
<tr>
<td>Fine-tuned on both + mirror pass</td>
<td>0.67</td>
<td>0.80</td>
<td>0.69</td>
<td>0.82</td>
<td>0.66</td>
<td>0.80</td>
<td>61</td>
<td>2</td>
<td>Within noise</td>
</tr>
<tr>
<td>Average of the 3 fine-tuned models + mirror pass</td>
<td>0.67</td>
<td>0.81</td>
<td>0.70</td>
<td>0.82</td>
<td>0.66</td>
<td>0.79</td>
<td>61</td>
<td>2</td>
<td>Within noise</td>
</tr>
<tr>
<td colspan="10"><strong>2.5D fine-tuned on hand traces (neighbour slices as extra input; 3 seeds)</strong></td>
</tr>
<tr>
<td>2.5D fine-tuned on expert 1</td>
<td>0.65–0.66</td>
<td>0.79–0.80</td>
<td><strong>0.72</strong></td>
<td><strong>0.84</strong></td>
<td>0.67</td>
<td>0.80</td>
<td>57–58</td>
<td>2</td>
<td>Best single score, above the experts' agreement</td>
</tr>
<tr>
<td>2.5D fine-tuned on expert 2</td>
<td><strong>0.65–0.66</strong></td>
<td><strong>0.79</strong></td>
<td>0.69–0.70</td>
<td>0.82–0.83</td>
<td>0.65–0.66</td>
<td>0.79–0.80</td>
<td>59–60</td>
<td>3</td>
<td>Worse than 2D; overall a tie, fails the noise rule</td>
</tr>
<tr>
<td colspan="10"><strong>MedSAM2 (released model, no training; box on one slice, carried through the stack)</strong></td>
</tr>
<tr>
<td>Box from our detector, whole slice</td>
<td>0.36</td>
<td>0.53</td>
<td>0.37</td>
<td>0.54</td>
<td>0.33</td>
<td>0.49</td>
<td>69</td>
<td>64</td>
<td>Keeps drawing past the ends</td>
</tr>
<tr>
<td>Box from our detector, zoomed window</td>
<td>0.35</td>
<td>0.52</td>
<td>0.39</td>
<td>0.56</td>
<td>0.32</td>
<td>0.48</td>
<td>68</td>
<td>47</td>
<td></td>
</tr>
<tr>
<td>Box from expert 1's trace, whole slice</td>
<td>0.36</td>
<td>0.53</td>
<td>0.36</td>
<td>0.53</td>
<td>0.32</td>
<td>0.48</td>
<td>69</td>
<td>51</td>
<td>Best case: the exact location</td>
</tr>
<tr>
<td>Box from expert 1's trace, zoomed window</td>
<td>0.38</td>
<td>0.55</td>
<td>0.40</td>
<td>0.57</td>
<td>0.36</td>
<td>0.52</td>
<td>69</td>
<td>34</td>
<td>Zoom helps slightly; far below the R-CNN</td>
</tr>
</tbody>
</table>

Round 9: the 5 high-resolution rats

Every model drops sharply on NUDZ's 0.2 mm protocol, mainly because the detector misses the small end slices. No model trained on this protocol. Rats 50, 60, 75, 90 and 110, re-sliced to the coronal view in two versions: 1 mm slices like the training scans, and the native 0.2 mm slices. Expert 2 has traced rats 50, 60, 90 and 110 (rat 75 still to come), so the expert 2 columns cover those four. Do not compare 1 mm and 0.2 mm scores with each other: averaging five slices smooths away some disagreement, so 1 mm scores run higher.

| **Test** | **1 mm slices: vs expert 1: IoU** | **1 mm slices: vs expert 1: Dice** | **1 mm: vs expert 2: IoU** | **1 mm: vs expert 2: Dice** | **1 mm: slices found (of 26)** | **0.2 mm slices: vs expert 1: IoU** | **0.2 mm slices: vs expert 1: Dice** | **0.2 mm: vs expert 2: IoU** | **0.2 mm: vs expert 2: Dice** | **0.2 mm: slices found (of 123)** |
|----|----|----|----|----|----|----|----|----|----|----|
| Expert 2's traces vs expert 1 (rats 50, 60, 90, 110) | 0.88 | 0.94 | — | — |  | 0.85 | 0.92 | — | — |  |
| R-CNN 2D, atlas-trained | 0.27 | 0.43 | 0.29 | 0.45 | 18 | 0.28 | 0.43 | 0.27 | 0.42 | 76 |
| R-CNN 2D, fine-tuned on expert 1 | 0.46 | 0.63 | 0.51 | 0.67 | 16 | 0.42 | 0.59 | 0.45 | 0.62 | 69 |
| R-CNN 2D, fine-tuned on expert 2 | 0.40 | 0.57 | 0.39 | 0.56 | 16 | 0.21 | 0.35 | 0.21 | 0.35 | 60 |
| R-CNN 2D, fine-tuned on both experts | 0.48 | 0.65 | 0.51 | 0.67 | 16 | 0.35 | 0.52 | 0.37 | 0.54 | 63 |
| R-CNN 2.5D, atlas-trained | 0.23 | 0.37 | 0.24 | 0.38 | 17 | 0.25 | 0.40 | 0.26 | 0.42 | 75 |
| R-CNN 2.5D, fine-tuned on expert 1 | 0.44 | 0.61 | 0.41 | 0.58 | 18 | 0.37 | 0.54 | 0.38 | 0.55 | 71 |
| R-CNN 2.5D, fine-tuned on expert 2 | 0.41 | 0.58 | 0.39 | 0.56 | 18 | 0.36 | 0.52 | 0.39 | 0.56 | 69 |
| MedSAM2, detector's box, whole slice | 0.32 | 0.48 | 0.18 | 0.29 | 21 | 0.22 | 0.36 | 0.14 | 0.23 | 118 |
| MedSAM2, detector's box, zoomed | 0.28 | 0.44 | 0.27 | 0.43 | 18 | 0.36 | 0.53 | 0.30 | 0.46 | 106 |
| MedSAM2, expert 1's box, whole slice | 0.35 | 0.52 | 0.19 | 0.29 | 20 | 0.07 | 0.12 | 0.16 | 0.26 | 88 |
| MedSAM2, expert 1's box, zoomed | 0.35 | 0.52 | 0.29 | 0.45 | 16 | 0.32 | 0.48 | 0.30 | 0.46 | 102 |

Tests we stopped or retired

| **Test** | **Result** | **Why we stopped** |
|----|----|----|
| End-slice rescue (round 8): lower the bar for drawing on end slices | Found 67 of 69 slices instead of 61, but false alarms rose from 2 to 13–18 and the fair Dice fell from about 0.80 to 0.74–0.78 (IoU was not recorded for this run) | Lowered every fair score; retired |
| Deformable atlas (3 preset settings) | IoU 0.53–0.60 / Dice 0.69–0.75, never above rigid (IoU 0.60 / Dice 0.75) | No gain; not tuned further on the test rats |
| SIGMA atlas (4 variants) | Best IoU 0.54 / Dice 0.70, below Waxholm | Its hypothalamus label follows a different definition |
| MedSAM2 fine-tuning | Not run | Untrained score about IoU 0.36 / Dice 0.54 even with a perfect box, and the project is ending |
| Replacing MedSAM2's mask decoder | Not run (read-up only) | MedSAM2 already has the usual fix, and its main failure is carrying the outline past the ends |
