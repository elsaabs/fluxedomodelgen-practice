#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 02 May 2024
Copyright CNRS
@author: david.coulette@ens-lyon.fr
"""

import numpy as np
import sympy as sp
import scipy as sc
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import h5py
import os
import sys
import io
import glob
import json
import fluxmodelgen as fgen
import mimicsmodels 
import pickle
import multiprocessing

MONTPELLIER_GARDEN_DATA = """
Day,Temp,Prcp,Date
0,7.0,0.0,12/19/12
1,7.7,1.5,12/20/12
2,8.1,2.1,12/21/12
3,8.3,0.0,12/22/12
4,9.8,0.3,12/23/12
5,8.5,0.2,12/24/12
6,11.9,0.4,12/25/12
7,12.0,0.0,12/26/12
8,11.2,0.0,12/27/12
9,11.3,0.0,12/28/12
10,9.3,2.8,12/29/12
11,10.3,0.0,12/30/12
12,8.6,0.0,12/31/12
13,7.0,0.2,01/01/13
14,8.3,0.0,01/02/13
15,8.3,0.2,01/03/13
16,7.8,0.0,01/04/13
17,8.6,0.2,01/05/13
18,5.8,0.2,01/06/13
19,8.4,0.0,01/07/13
20,4.8,0.2,01/08/13
21,6.7,0.0,01/09/13
22,8.6,0.0,01/10/13
23,8.6,0.0,01/11/13
24,7.3,0.2,01/12/13
25,7.9,0.0,01/13/13
26,6.7,0.0,01/14/13
27,7.6,2.2,01/15/13
28,7.5,2.3,01/16/13
29,7.2,0.6,01/17/13
30,7.0,1.0,01/18/13
31,6.8,10.3,01/19/13
32,6.9,0.3,01/20/13
33,7.0,0.2,01/21/13
34,7.1,0.0,01/22/13
35,7.2,7.9,01/23/13
36,7.1,0.2,01/24/13
37,7.2,0.0,01/25/13
38,7.4,0.4,01/26/13
39,7.3,8.9,01/27/13
40,7.5,0.0,01/28/13
41,4.8,0.0,01/29/13
42,6.3,0.0,01/30/13
43,7.5,0.0,01/31/13
44,7.6,0.0,02/01/13
45,7.6,0.0,02/02/13
46,7.5,0.0,02/03/13
47,7.3,0.0,02/04/13
48,7.2,2.6,02/05/13
49,7.2,0.0,02/06/13
50,7.4,0.0,02/07/13
51,7.5,0.0,02/08/13
52,7.5,0.0,02/09/13
53,7.4,9.8,02/10/13
54,7.4,0.0,02/11/13
55,4.3,0.0,02/12/13
56,7.1,0.0,02/13/13
57,8.0,0.0,02/14/13
58,8.2,0.0,02/15/13
59,5.9,0.0,02/16/13
60,5.8,0.0,02/17/13
61,3.9,0.8,02/18/13
62,5.9,0.2,02/19/13
63,6.2,0.2,02/20/13
64,6.5,0.0,02/21/13
65,4.8,0.0,02/22/13
66,-1.0,0.0,02/23/13
67,1.1,0.0,02/24/13
68,0.9,0.0,02/25/13
69,1.7,0.0,02/26/13
70,6.5,0.0,02/27/13
71,6.3,0.2,02/28/13
72,6.7,0.0,03/01/13
73,8.8,0.0,03/02/13
74,7.3,0.0,03/03/13
75,6.0,1.6,03/04/13
76,8.9,53.4,03/05/13
77,9.1,21.4,03/06/13
78,8.2,9.9,03/07/13
79,14.7,0.0,03/08/13
80,10.8,0.0,03/09/13
81,9.9,3.6,03/10/13
82,10.7,0.4,03/11/13
83,8.7,0.0,03/12/13
84,6.5,0.2,03/13/13
85,5.6,0.0,03/14/13
86,6.6,0.0,03/15/13
87,6.9,1.2,03/16/13
88,10.4,76.1,03/17/13
89,8.6,0.0,03/18/13
90,7.3,8.1,03/19/13
91,11.5,0.2,03/20/13
92,7.7,0.0,03/21/13
93,6.1,2.2,03/22/13
94,9.7,22.4,03/23/13
95,10.0,10.1,03/24/13
96,11.5,0.2,03/25/13
97,10.3,0.0,03/26/13
98,8.9,20.2,03/27/13
99,12.8,45.0,03/28/13
100,11.0,9.3,03/29/13
101,13.4,0.4,03/30/13
102,11.7,0.0,03/31/13
103,5.7,11.5,04/01/13
104,11.5,0.0,04/02/13
105,11.7,0.0,04/03/13
106,9.8,3.4,04/04/13
107,11.2,1.2,04/05/13
108,7.5,16.3,04/06/13
109,10.7,0.0,04/07/13
110,10.1,0.8,04/08/13
111,9.4,0.0,04/09/13
112,11.9,0.0,04/10/13
113,11.6,0.8,04/11/13
114,13.1,0.0,04/12/13
115,13.5,0.0,04/13/13
116,11.1,0.0,04/14/13
117,12.6,0.0,04/15/13
118,16.2,0.0,04/16/13
119,15.3,0.0,04/17/13
120,15.8,0.0,04/18/13
121,14.5,1.2,04/19/13
122,11.4,0.4,04/20/13
123,12.6,0.0,04/21/13
124,11.3,0.0,04/22/13
125,13.7,0.0,04/23/13
126,12.8,0.0,04/24/13
127,15.8,0.6,04/25/13
128,14.9,4.0,04/26/13
129,11.7,6.0,04/27/13
130,4.8,9.7,04/28/13
131,11.1,16.7,04/29/13
132,13.8,3.3,04/30/13
133,15.1,0.2,05/01/13
134,13.2,0.0,05/02/13
135,16.5,0.0,05/03/13
136,14.4,0.0,05/04/13
137,15.8,0.2,05/05/13
138,16.3,0.0,05/06/13
139,18.0,0.0,05/07/13
140,16.5,0.2,05/08/13
141,19.7,1.0,05/09/13
142,18.0,0.0,05/10/13
143,14.0,0.0,05/11/13
144,16.3,0.0,05/12/13
145,17.1,0.0,05/13/13
146,15.2,1.8,05/14/13
147,15.7,1.4,05/15/13
148,12.7,0.2,05/16/13
149,12.5,2.0,05/17/13
150,14.2,5.5,05/18/13
151,13.4,0.0,05/19/13
152,13.1,0.0,05/20/13
153,14.0,0.0,05/21/13
154,15.7,0.0,05/22/13
155,15.5,0.0,05/23/13
156,11.9,0.4,05/24/13
157,12.4,0.0,05/25/13
158,13.8,0.0,05/26/13
159,11.1,0.0,05/27/13
160,13.7,3.6,05/28/13
161,13.2,0.0,05/29/13
162,14.6,0.0,05/30/13
163,15.3,0.0,05/31/13
164,20.9,0.0,06/01/13
165,22.2,0.0,06/02/13
166,20.0,0.0,06/03/13
167,16.0,0.0,06/04/13
168,15.8,0.0,06/05/13
169,15.8,0.0,06/06/13
170,16.4,0.0,06/07/13
171,14.6,12.7,06/08/13
172,16.4,33.6,06/09/13
173,17.6,0.0,06/10/13
174,19.5,0.0,06/11/13
175,22.8,0.0,06/12/13
176,21.9,0.0,06/13/13
177,21.9,0.0,06/14/13
178,21.7,0.0,06/15/13
179,21.4,0.0,06/16/13
180,21.6,0.0,06/17/13
181,22.2,3.2,06/18/13
182,20.1,0.2,06/19/13
183,20.7,0.0,06/20/13
184,21.1,0.0,06/21/13
185,22.0,0.0,06/22/13
186,21.6,0.0,06/23/13
187,19.2,0.0,06/24/13
188,20.2,0.0,06/25/13
189,20.2,0.0,06/26/13
190,17.5,0.0,06/27/13
191,19.8,0.0,06/28/13
192,19.9,0.0,06/29/13
193,24.0,0.0,06/30/13
194,19.0,0.0,07/01/13
195,21.3,6.5,07/02/13
196,21.4,1.0,07/03/13
197,25.2,0.0,07/04/13
198,24.6,0.0,07/05/13
199,25.0,0.0,07/06/13
200,25.9,0.0,07/07/13
201,24.8,2.8,07/08/13
202,24.5,0.2,07/09/13
203,24.4,0.0,07/10/13
204,24.6,0.0,07/11/13
205,24.1,0.0,07/12/13
206,25.4,0.0,07/13/13
207,24.7,0.0,07/14/13
208,25.9,0.0,07/15/13
209,25.4,0.0,07/16/13
210,26.0,6.0,07/17/13
211,24.2,1.0,07/18/13
212,23.7,0.0,07/19/13
213,24.2,0.2,07/20/13
214,24.0,0.0,07/21/13
215,24.4,0.0,07/22/13
216,24.2,0.0,07/23/13
217,26.2,0.0,07/24/13
218,26.3,0.0,07/25/13
219,26.8,0.0,07/26/13
220,25.4,0.0,07/27/13
221,27.7,3.4,07/28/13
222,24.2,0.6,07/29/13
223,22.6,0.0,07/30/13
224,24.7,0.0,07/31/13
225,23.3,0.0,08/01/13
226,23.1,0.0,08/02/13
227,24.9,0.0,08/03/13
228,27.1,0.0,08/04/13
229,25.8,0.0,08/05/13
230,25.4,8.3,08/06/13
231,20.8,15.4,08/07/13
232,22.3,0.0,08/08/13
233,24.5,0.0,08/09/13
234,24.8,0.0,08/10/13
235,23.4,0.0,08/11/13
236,24.6,0.0,08/12/13
237,25.3,0.0,08/13/13
238,22.5,0.0,08/14/13
239,24.8,0.0,08/15/13
240,22.2,0.0,08/16/13
241,22.9,0.0,08/17/13
242,23.8,0.0,08/18/13
243,23.7,0.0,08/19/13
244,23.3,0.0,08/20/13
245,25.4,0.0,08/21/13
246,20.3,0.0,08/22/13
247,22.4,0.0,08/23/13
248,23.4,0.0,08/24/13
249,21.9,0.0,08/25/13
250,19.0,0.0,08/26/13
251,20.2,0.0,08/27/13
252,21.9,0.0,08/28/13
253,21.3,0.0,08/29/13
254,23.1,0.0,08/30/13
255,21.7,0.0,08/31/13
256,22.9,0.0,09/01/13
257,22.4,0.0,09/02/13
258,20.9,0.0,09/03/13
259,21.4,0.0,09/04/13
260,21.2,0.0,09/05/13
261,20.6,0.2,09/06/13
262,19.5,13.1,09/07/13
263,20.5,0.0,09/08/13
264,19.1,0.0,09/09/13
265,22.4,0.0,09/10/13
266,17.6,0.0,09/11/13
267,16.2,0.0,09/12/13
268,19.8,0.0,09/13/13
269,18.3,0.8,09/14/13
270,17.9,0.0,09/15/13
271,15.6,0.6,09/16/13
272,18.4,0.0,09/17/13
273,21.3,0.0,09/18/13
274,20.8,0.0,09/19/13
275,17.3,0.0,09/20/13
276,18.6,0.0,09/21/13
277,18.0,0.0,09/22/13
278,17.5,0.0,09/23/13
279,16.1,0.2,09/24/13
280,21.4,0.0,09/25/13
281,18.9,0.4,09/26/13
282,19.6,0.2,09/27/13
283,20.1,3.8,09/28/13
284,21.3,1.8,09/29/13
285,21.0,0.0,09/30/13
286,19.9,0.0,10/01/13
287,20.6,0.0,10/02/13
288,17.8,0.0,10/03/13
289,19.0,88.0,10/04/13
290,20.1,0.0,10/05/13
291,16.7,0.0,10/06/13
292,16.5,0.0,10/07/13
293,15.6,0.0,10/08/13
294,16.4,0.0,10/09/13
295,12.5,0.0,10/10/13
296,11.0,0.0,10/11/13
297,7.8,0.0,10/12/13
298,14.0,0.0,10/13/13
299,16.0,0.0,10/14/13
300,15.0,0.2,10/15/13
301,21.1,0.0,10/16/13
302,18.5,0.0,10/17/13
303,14.3,1.8,10/18/13
304,17.7,0.2,10/19/13
305,18.7,3.6,10/20/13
306,17.6,0.2,10/21/13
307,19.5,2.0,10/22/13
308,21.8,0.2,10/23/13
309,14.3,0.0,10/24/13
310,19.5,0.0,10/25/13
311,19.7,0.2,10/26/13
312,22.4,0.4,10/27/13
313,17.2,0.0,10/28/13
314,14.3,0.0,10/29/13
315,12.7,0.0,10/30/13
316,11.4,0.0,10/31/13
317,12.8,0.0,11/01/13
318,16.7,0.0,11/02/13
319,15.6,0.2,11/03/13
320,12.2,1.4,11/04/13
321,12.6,0.0,11/05/13
322,17.6,0.0,11/06/13
323,16.1,0.0,11/07/13
324,12.8,1.2,11/08/13
325,13.7,0.0,11/09/13
326,15.2,0.0,11/10/13
327,12.6,0.0,11/11/13
328,7.6,0.0,11/12/13
329,8.9,0.0,11/13/13
330,7.7,0.0,11/14/13
331,8.3,0.2,11/15/13
332,10.1,0.0,11/16/13
333,8.6,7.8,11/17/13
334,10.0,33.7,11/18/13
335,11.0,1.2,11/19/13
336,6.8,0.0,11/20/13
337,6.2,0.8,11/21/13
338,5.0,0.0,11/22/13
339,6.5,0.0,11/23/13
340,9.9,0.0,11/24/13
341,5.9,0.0,11/25/13
342,3.4,0.0,11/26/13
343,2.4,0.0,11/27/13
344,0.8,0.0,11/28/13
345,2.1,0.0,11/29/13
346,3.7,0.0,11/30/13
347,5.6,0.0,12/01/13
348,2.3,0.2,12/02/13
349,6.5,0.0,12/03/13
350,6.6,0.2,12/04/13
351,5.7,0.0,12/05/13
352,4.9,0.2,12/06/13
353,6.9,0.0,12/07/13
354,6.4,0.0,12/08/13
355,4.6,0.0,12/09/13
356,3.9,0.2,12/10/13
357,5.5,0.0,12/11/13
358,9.2,0.0,12/12/13
359,10.6,0.0,12/13/13
360,8.4,0.0,12/14/13
361,6.5,0.2,12/15/13
362,6.1,0.0,12/16/13
363,9.7,0.2,12/17/13
364,10.1,2.0,12/18/13
365,10.8,7.9,12/19/13
366,9.0,0.8,12/20/13
367,7.8,4.2,12/21/13
368,11.0,0.4,12/22/13
369,9.3,0.0,12/23/13
370,10.5,0.0,12/24/13
371,14.4,0.0,12/25/13
372,9.7,0.0,12/26/13
373,8.4,3.2,12/27/13
374,8.4,7.1,12/28/13
375,8.2,0.0,12/29/13
376,5.1,0.0,12/30/13
377,1.8,5.2,12/31/13
378,7.9,0.4,01/01/14
379,12.0,0.4,01/02/14
380,7.6,6.6,01/03/14
381,11.3,10.8,01/04/14
382,9.9,0.0,01/05/14
383,7.2,0.6,01/06/14
384,9.3,1.2,01/07/14
385,11.6,0.0,01/08/14
386,11.6,0.0,01/09/14
387,9.4,0.0,01/10/14
388,10.1,0.0,01/11/14
389,10.1,0.0,01/12/14
390,8.7,3.0,01/13/14
391,6.6,0.0,01/14/14
392,4.7,1.2,01/15/14
393,7.2,6.0,01/16/14
394,7.8,0.2,01/17/14
395,9.5,14.4,01/18/14
396,9.9,13.1,01/19/14
397,9.4,0.0,01/20/14
398,8.4,0.0,01/21/14
399,3.1,0.8,01/22/14
400,7.2,0.0,01/23/14
401,8.7,0.2,01/24/14
402,8.0,0.6,01/25/14
403,10.3,0.0,01/26/14
404,10.4,0.0,01/27/14
405,7.2,0.8,01/28/14
406,6.1,4.8,01/29/14
407,5.0,3.4,01/30/14
408,5.0,0.2,01/31/14
409,2.7,4.0,02/01/14
410,8.4,0.0,02/02/14
411,3.5,2.6,02/03/14
412,7.4,1.2,02/04/14
413,7.2,0.6,02/05/14
414,6.7,0.4,02/06/14
415,12.5,1.0,02/07/14
416,5.4,0.4,02/08/14
417,9.6,9.7,02/09/14
418,10.5,0.6,02/10/14
419,7.3,0.0,02/11/14
420,11.3,0.0,02/12/14
421,7.4,0.2,02/13/14
422,8.2,0.0,02/14/14
423,11.7,0.6,02/15/14
424,10.0,0.0,02/16/14
425,6.4,0.2,02/17/14
426,9.1,0.0,02/18/14
427,12.2,0.0,02/19/14
428,7.7,0.0,02/20/14
429,10.8,0.0,02/21/14
430,8.7,0.0,02/22/14
431,7.9,0.2,02/23/14
432,7.4,0.6,02/24/14
433,9.8,13.3,02/25/14
434,9.2,0.0,02/26/14
435,8.2,0.4,02/27/14
436,9.0,0.8,02/28/14
437,9.7,0.0,03/01/14
438,8.1,6.9,03/02/14
439,8.3,0.0,03/03/14
440,9.4,0.0,03/04/14
441,10.4,0.0,03/05/14
442,10.8,0.0,03/06/14
443,9.1,0.0,03/07/14
444,10.1,0.2,03/08/14
445,9.2,0.0,03/09/14
446,9.8,0.0,03/10/14
447,8.2,0.0,03/11/14
448,8.9,0.2,03/12/14
449,9.5,0.0,03/13/14
450,11.7,0.0,03/14/14
451,13.2,0.0,03/15/14
452,18.1,0.0,03/16/14
453,15.7,0.0,03/17/14
454,12.3,0.0,03/18/14
455,14.2,0.0,03/19/14
456,9.6,0.0,03/20/14
457,13.5,3.0,03/21/14
458,12.5,1.4,03/22/14
459,9.7,0.0,03/23/14
460,10.7,0.0,03/24/14
461,9.3,0.2,03/25/14
462,10.4,0.0,03/26/14
463,9.0,0.0,03/27/14
464,7.1,0.0,03/28/14
465,10.5,0.0,03/29/14
466,11.9,0.0,03/30/14
467,11.3,0.2,03/31/14
468,13.3,0.2,04/01/14
469,14.8,0.8,04/02/14
470,13.8,3.4,04/03/14
471,15.8,0.0,04/04/14
472,17.6,0.0,04/05/14
473,14.8,0.2,04/06/14
474,14.4,0.0,04/07/14
475,17.4,4.0,04/08/14
476,13.7,0.0,04/09/14
477,13.7,0.0,04/10/14
478,12.8,0.2,04/11/14
479,16.7,0.0,04/12/14
480,18.6,0.0,04/13/14
481,14.8,0.0,04/14/14
482,16.5,0.0,04/15/14
483,12.0,0.0,04/16/14
484,11.0,0.2,04/17/14
485,13.4,0.0,04/18/14
486,14.4,0.0,04/19/14
487,9.0,3.0,04/20/14
488,13.2,0.2,04/21/14
489,12.3,9.7,04/22/14
490,16.5,0.0,04/23/14
491,16.1,2.0,04/24/14
492,14.4,2.0,04/25/14
493,14.7,2.4,04/26/14
494,14.1,0.0,04/27/14
495,15.1,0.0,04/28/14
496,16.6,0.0,04/29/14
497,16.6,0.0,04/30/14
498,14.9,0.0,05/01/14
499,16.5,0.0,05/02/14
500,18.7,0.0,05/03/14
501,14.5,0.0,05/04/14
502,13.2,0.0,05/05/14
503,12.4,0.0,05/06/14
504,19.0,0.0,05/07/14
505,17.0,0.0,05/08/14
506,20.9,0.0,05/09/14
507,19.7,0.0,05/10/14
508,19.4,0.0,05/11/14
509,17.3,0.0,05/12/14
510,15.3,0.0,05/13/14
511,15.0,0.0,05/14/14
512,17.3,0.0,05/15/14
513,15.9,0.0,05/16/14
514,16.1,0.0,05/17/14
515,14.6,6.9,05/18/14
516,13.3,13.3,05/19/14
517,16.7,4.4,05/20/14
518,17.4,4.8,05/21/14
519,17.2,0.0,05/22/14
520,14.4,1.4,05/23/14
521,13.7,0.0,05/24/14
522,15.1,0.0,05/25/14
523,13.0,0.0,05/26/14
524,16.8,0.2,05/27/14
525,14.3,0.0,05/28/14
526,18.2,0.0,05/29/14
527,19.8,2.6,05/30/14
528,20.3,0.0,05/31/14
529,18.7,0.0,06/01/14
530,18.8,0.0,06/02/14
"""


def dict_from_json(filename):
    with open(filename, 'r') as f:
        res = json.load(f)
    return res

# small classes to load parameters and equilibria stored in hdf5 files using the fotran code by YP. 
class MimicsParams:
    def __init__(self,fname):
        self.data = {}
        shapes = {}
        with h5py.File(fname,'r') as f:
            for k,d in f.items():
                _tmp = np.empty_like(d)
                _tmp[()] = d[()]
                self.data[k] = _tmp
                shapes[k]=_tmp.shape
        self.shape = set(shapes.values())
        assert(len(self.shape) == 1)
        self.shape = list(self.shape)[0]
        self.nlayers,self.nsites = self.shape
    def get_params(self,depth,site):
        res = {k:d[depth,site] for k,d in self.data.items()}
        return res

class ValidationData:
    def __init__(self,filename_prof,filename_params):
        self.filenames_prof = filename_prof
        self.filenames_params = filename_params
        self.data_prof = pd.read_csv(filename_prof,header=0,skiprows=[1,2],sep='\t')
        self.data_params = pd.read_csv(filename_params,header=0,skiprows=[2,],sep=r'\s+')
        self.opt_params = pd.read_csv(filename_params,header=None,skiprows=[0,1],sep=r'\s+')


def get_montpellier_garden_lit_mic_dec(dpath):
    mic_fname = os.path.join(dpath,'mimics_mic_common_garden.json')
    mic_d = dict_from_json(mic_fname)
    sub_fname = os.path.join(dpath,'mimics_subs_common_garden.json')
    sub_d = dict_from_json(sub_fname)
    ref_dec_fname = os.path.join(dpath,'ref_dec_common_garden.json')
    ref_dec_d = dict_from_json(ref_dec_fname)
    CNP_fname = os.path.join(dpath,'CNP_common_garden.json')
    CNP_d = dict_from_json(CNP_fname)
    return mic_d, sub_d,CNP_d,ref_dec_d

def get_montpellier_garden_temperature():
    cl_df = pd.read_csv(io.StringIO(MONTPELLIER_GARDEN_DATA),
                        index_col=0,
                        dtype={k:np.float64 for k in ['Temp']}
                        )
    env_d = {k:d for k,d in cl_df.to_dict().items()
                              if k in ['Temp']}
    return np.array(list(env_d['Temp'].values()))

def get_mimics_params(xopt=None):
    """
    Generates : 
    - a dictonnary for constant in time parameters
    - a unified utility function returning time-varying parameters as a function of t

    Both are built from a collection of various functions. Time dependency
    is detected using function signatures (any function having t in its signature
    is assumed time-dependent)
    """
    import inspect
    if (xopt is None):
        xopt = np.ones((5,))

    # common metaparameters
    #xav = xopt(1); xak= xopt(2); xdesorp = xopt(3); xbeta=xopt(4)
    print(xopt)
    print(xopt.shape)
    xav,xak,xdesorp,xbeta,xdiffsoc = tuple(v for v in xopt)
    # xav = xopt[0] # xopt(1)
    # xdiffsoc = xopt[4]#xdiffsoc=xopt(5)
    clay = 0.2
    fmetave =  0.65   # xbeta=1.0
    fcnpp=800.0 #
    # constant parameters
    # from routine vmic_param_constant
    # produces 
    #Q1=4,Q2=4  (used for Q1x, Q2x)
    # fs=0.05,fm=0.05
    # sdepth, fracroot,diffsocx

    mtp_temps = get_montpellier_garden_temperature()
    max_day = mtp_temps.shape[0]-1
    def get_temp(t):
        iday = min(int(t) // 24,max_day)
        temp = mtp_temps[iday]
        return temp

    def get_vmic_const_params():
        res = {
            'fs': 0.05,
            'fm': 0.05,
            "Q1":4.0,
            "Q2":4.0,
        }
        return res
    
    # from routine mget  (possibly time dependant, but actually constant)
    def get_mge_params():
        res = {
        'mgeR1':0.55,
        'mgeR2':0.25,
        'mgeR3':0.55,
        'mgeK1':0.75,
        'mgeK2':0.35,
        'mgeK3':0.35, #0.75,
        }
        return res
    # from routine bgc_fractions
    # produces Im,Is,(aka cinputm,cinputs), fractions f{r,k}2{p,a,c}x
    # also produces C:N input ratios which are not directly used.
    def get_bgcfr_params(
                         # clay=1.0,
                         # fmetave=1.0
                        ):

        fmicsom1=0.432
        fmicsom2=0.098
        fmicsom3=10.56
        fmicsom4=29.78
        fmicsom5=2.61        
        res = {
        'Im':0.0,
        'Is':0.0,
        'fr2p':fmicsom1 * 0.30 * np.exp(1.3*clay),
        'fk2p':fmicsom2 * 0.20 * np.exp(0.8*clay),
        }
        #
        res['fr2c'] = min(1.0-res['fr2p'], fmicsom3 * 0.10 * np.exp(-fmicsom5 * fmetave))
        res['fk2c'] = min(1.0-res['fk2p'], fmicsom4 * 0.30 * np.exp(-fmicsom5 * fmetave))
        #
        res['fr2a'] = 1.0-res['fr2p']-res['fr2c']
        res['fk2a'] = 1.0-res['fk2p']-res['fk2c']
        return res
    #
    # form subroutine turnovert
    # produces : 
    #tvmic{R,K} from fncpp,xtv=100,fmetave
    # betamic{R,K} from xbeta
    def get_turnover_params(
                            # xbeta=1.0,
                            # fcnpp=1.0,
                            # fmetave=1.0,
                            ):
        # xbeta = 1.0
        # fcnpp = 1.0
        # fmetave = 1.0
        xtv = 100.0
        tvref = np.sqrt(fcnpp/xtv)
        tvref = max(0.6,min(1.3,tvref)) # 0.8-1.2 based on Wieder et al., 2015    
        betamic = 1.0
        res = {
        'tvmicR':0.00052 * tvref * np.exp(0.3 * fmetave) ,
        'tvmicK':0.00024 * tvref * np.exp(0.1 * fmetave),
        'betamicR':betamic*xbeta,
        'betamicK':betamic*xbeta,
        }
        return res
    # subroutine desorpt
    # produces desorp as a function of "xdesorp" and "clay"
    def get_desorp_params(
                          # xdesorp=1.0,
                          # clay=1.0
                         ):
        # xdesorp=1.0
        res = {
        'desorp':xdesorp * (1.5e-5) * np.exp(-1.5*clay)
        }
        return res
    # from subroutine Kmt
    # produces : K1,K2,K3,J1,J2,J3
    # they are used to produce K1x,....
    def get_K_params(t
                    # xak=1.0,
                     # clay = 1.0,
                     # tavg  = 1.0
                    ):
        tavg = get_temp(t)
        # xak=1.0
        sk =0.017
        skx=0.027
        ak = 10.0
        bk = 3.19
        xk1 =8.0
        xk2 =2.0
        xk3 =4.0
        xj1 =2.0
        xj2 =4.0
        xj3 =6.0
        xkclay = 1.0/np.exp(-2.0*np.sqrt(clay))
        km = xak * ak * np.exp(sk * tavg + bk)  # arhenius-like
        kmx = xak * ak * np.exp(skx * tavg + bk)
        res = {
        'K1':km/xk1,
        'K2':kmx/xk2,
        'K3':km*xkclay/xk3,
        'J1':km/xj1,
        'J2':kmx/xj2,
        'J3':km*xkclay/xj3,
        }
        return res
    #
    
    # from subroutine Vmaxt
    # produces V1,V2,V3,W1,W2,W3
    def get_V_params(t
                     # xav=1.0,
                     # tavg=1.0
                    ):
        
        tavg = get_temp(t)
        sv = 0.063
        av = 8.0e-6
        bv = 5.47
        xv1= 10.0
        xv2= 2.0
        xv3= 10.0
        xw1= 3.0
        xw2= 3.0
        xw3= 2.0
        delt = 1.0 # the timescale should no be there... 
        vmax = xav * av * np.exp(sv*tavg+ bv) * delt
        res = {
        'V1':xv1*vmax,
        'V2':xv2*vmax,
        'V3':xv3*vmax,
        'W1':xw1*vmax,
        'W2':xw2*vmax,
        'W3':xw3*vmax,
        }
        return res
    
    src_funcs = {
        'vmic_param_constant':get_vmic_const_params,
        'mget':get_mge_params,
        'bgcfr':get_bgcfr_params,
        'turnover':get_turnover_params,
        'desorp':get_desorp_params,
        'Kmt':get_K_params,
        'Vmt':get_V_params,
    }
    
    cfuncs_l = []
    vfuncs_l = []
    for k,f in src_funcs.items():
        if ('t' in inspect.signature(f).parameters.keys()):
            vfuncs_l.append(k)
        else:
            cfuncs_l.append(k)
    cparams = {}
    for k in cfuncs_l:
        r = src_funcs[k]()
        for kk,d in r.items():
            cparams[kk] = d
    vparams_l = []
    for k in vfuncs_l:
        r = src_funcs[k](0)
        for kk,d in r.items():
            vparams_l.append(kk)
    print('constant params ({})'.format(len(cparams)))
    print(list(cparams.keys()))
    print('variable params ({})'.format(len(vparams_l)))
    print(vparams_l)
    
    def get_vparam_func(t):
        res = {}
        for kf in vfuncs_l:
            r = src_funcs[kf](t)
            for k,d in r.items():
                res[k] = d
        return res
    return cparams, get_vparam_func, get_temp


def get_decay_db(emod,opt_p,with_full_sol=False):
    cparams,vp_func, temp_func = get_mimics_params(opt_p)
    pool_order = ['LITm','LITs','MICr','MICk','SOCp','SOCc','SOCa','Sm','Ss','CO2']
    f,df,X,vlist,p2vred,fraw,dfraw = emod.get_model_funcs(const_params=cparams,
                                                          pool_order=pool_order,
                                                          # only_active=True,
                                                          vpar_func=vp_func,
                                                         )
    ndays = 529
    nhours = ndays*24
    htimes = np.array(range(nhours))
    ystart = np.zeros(len(vlist))
    scal = 1.0 / (96*96)
    res = {}
    if (with_full_sol):
        res_sol={}
    for k in list(cg_sub_dat.keys()):
        sel_sub,sel_mic = cg_sub_dat[k],cg_mic_dat[k]
        ystart = np.zeros(len(vlist))
        ystart[0] = sel_sub['LITm']['init'] *scal
        ystart[1] = sel_sub['LITs']['init'] *scal
        ystart[2] = sel_mic['MICr']['init'] *scal
        ystart[3] = sel_mic['MICk']['init'] *scal
        ystart[6] = sel_sub['SOCa']['init'] *scal
        
        y = sc.integrate.odeint(func=f,y0=ystart,t=htimes,
                                Dfun=df
                               )
    
        res[k] = {
            'LITm':{'init':ystart[0],'end':y[-1,0]},
            'LITs':{'init':ystart[1],'end':y[-1,1]},
            'MICr':{'init':ystart[2],'end':y[-1,2]},
            'MICk':{'init':ystart[3],'end':y[-1,3]},
            'SOCa':{'init':ystart[6],'end':y[-1,6]},
        }
        if (with_full_sol):
            res_sol[k] = (htimes,p2vred,y)
    if (with_full_sol):
        return res,res_sol
    else:
        return res


def reload_xav_scan_data(dump_dir):
    with open(os.path.join(dump_dir,'xav_vals.pickle'),'rb') as f:
        xav_vals = pickle.load(f)
    print(xav_vals)
    dec_vals = {}
    for iav in xav_vals.keys():
        fpath = os.path.join(dump_dir,'decay_{:04d}.pickle'.format(iav))
        with open(fpath,'rb') as f:
            dec_vals[iav] = pickle.load(f)

    mimics_dec = {}

    for kk,dd in dec_vals.items():
        mimics_dec[kk] = {}
        for k,d in dd.items():
            _m_init = sum(dd['init'] for dd in d.values())
            _m_end = sum(dd['end'] for dd in d.values())
            mimics_dec[kk][k] = (_m_init-_m_end)/_m_init
    return xav_vals,dec_vals,mimics_dec

if (__name__=="__main__"):
    if (len(sys.argv) == 3):
        dump_dir = sys.argv[1]
        nb_proc = int(sys.argv[2])
    else:
        print('REquired args dup_dir, number of proc')    # mettre 1 pour nombre de processeurs
        exit()
    os.makedirs(dump_dir,exist_ok=True)
    sim_dir = "./data_yp_noturb/"
    params_files = glob.glob(os.path.join(sim_dir,"mimics_params.hdf5"))
    print(params_files)
    mmparams = MimicsParams(params_files[0])
    fprof = os.path.join(sim_dir,"profile_validation.txt")
    fparams = os.path.join(sim_dir,"params1.txt")
    vdat = ValidationData(fprof,fparams)
    cg_mic_dat,cg_sub_dat,CNP_dat,cg_ref_dec = get_montpellier_garden_lit_mic_dec('./data_common_garden_dement/')

    flux_desc = mimicsmodels.mimics_fluxes['kinetics1']
    emod = fgen.EDOFluxModel(flux_desc)


    def task_func(t):
        iav,xav = t
        print('Task {}'.format(t),flush=True)
        opt_p = np.copy(vdat.opt_params.values[0])
        opt_p[0] = xav
        res = get_decay_db(emod,opt_p,with_full_sol=False)
        fpath = os.path.join(dump_dir,'decay_{:04d}.pickle'.format(iav))
        with open(fpath,'wb') as f:
            pickle.dump(res,f,pickle.HIGHEST_PROTOCOL)

    scan_v_fpath = os.path.join(dump_dir,'xav_vals.pickle')
    # xav_arr = np.linspace(1.0e-2,5.0e-1,4*nb_proc)
    # xav_arr = np.linspace(2.0e-2,2.5e-1,5*nb_proc)
    xav_arr = np.linspace(2.0e-2,2.5e-1,20*nb_proc)   # prendre un array d'une valeur
    
    xav_vals = {i:v for i,v in enumerate(xav_arr)}
    print("Starting xav scan", flush=True)
    with open(scan_v_fpath,'wb') as f:
        pickle.dump(xav_vals,f,pickle.HIGHEST_PROTOCOL)

    tasks_params = list(xav_vals.items())

    with multiprocessing.Pool(nb_proc) as p:
        chk= p.map(task_func,tasks_params)
    

    