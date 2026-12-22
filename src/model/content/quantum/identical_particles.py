import math

from ..registry import register_lesson

THEORY = r"""
<h2>Почему атомы не съёживаются</h2>
<p>В атоме неона десять электронов. Энергетически всем им выгодно собраться на нижнем уровне, вплотную к ядру. Тогда химии не было бы: атомы с ростом заряда ядра становились бы меньше и инертнее. На деле электроны занимают уровень за уровнем. Никакая сила отталкивания этого не объясняет. Причина глубже: все электроны абсолютно одинаковы, и квантовая механика относится к этому серьёзнее классической.</p>

<h3>Неразличимость</h3>
<p>Два бильярдных шара можно пометить краской или проследить за их траекториями. У электронов нет ни меток, ни траекторий. Если две частицы сблизились и разошлись, вопрос «которая из них первая?» не имеет смысла: ни один опыт не даст ответа.</p>
<p>Введём оператор перестановки \(\hat P_{12}\psi(1,2)=\psi(2,1)\), где цифра обозначает координаты и спин частицы. Состояния до и после перестановки неотличимы, поэтому могут различаться только множителем. Две перестановки возвращают всё на место, \(\hat P_{12}^2=1\), и множитель равен \(+1\) или \(-1\).</p>
<div class="key"><p>\[ \psi(2,1)=+\psi(1,2)\ \text{— бозоны},\qquad \psi(2,1)=-\psi(1,2)\ \text{— фермионы} \]</p></div>
<p>Знак — свойство вида частиц. Он сохраняется навсегда: гамильтониан симметричен и с перестановкой коммутирует. В релятивистской теории доказывают <b>теорему о связи спина со статистикой</b>: частицы с целым спином — бозоны (фотон, ядро \(^4\)He как целое), с полуцелым — фермионы (электрон, протон, нейтрон, ядро \(^3\)He). Составная частица ведёт себя как целое, пока процессы не затрагивают её внутреннего строения: чётное число фермионов образует бозон.</p>

<h3>Как построить состояние</h3>
<p>Пусть частицы не взаимодействуют и заняты одночастичные состояния \(\varphi_a\) и \(\varphi_b\). Произведение \(\varphi_a(1)\varphi_b(2)\) приписывает частицам номера, и для одинаковых частиц оно не годится. Нужны комбинации</p>
<p>\[ \psi_\pm=\frac{1}{\sqrt2}\left[\varphi_a(1)\varphi_b(2)\pm\varphi_b(1)\varphi_a(2)\right],\qquad a\ne b. \]</p>
<p>При \(a=b\) функция \(\psi_-\) обращается в нуль. Это <b>принцип Паули</b>: два одинаковых фермиона не могут находиться в одном одночастичном состоянии (с учётом спина). Для \(N\) фермионов антисимметричную комбинацию записывают как <b>определитель Слэтера</b>:</p>
<p>\[ \psi=\frac{1}{\sqrt{N!}}\begin{vmatrix}\varphi_a(1)&\varphi_b(1)&\cdots\\\varphi_a(2)&\varphi_b(2)&\cdots\\\vdots&\vdots&\ddots\end{vmatrix} \]</p>
<p>Перестановка двух частиц меняет местами строки, и знак меняется. Если заняты два одинаковых состояния, совпадают два столбца, и определитель равен нулю.</p>
<table><thead><tr><th>Две частицы на трёх уровнях</th><th>Правило подсчёта</th><th>Число состояний</th></tr></thead><tbody>
<tr><td>Различимые</td><td>\(g^N\)</td><td>9</td></tr>
<tr><td>Бозоны</td><td>\(\dfrac{(g+N-1)!}{N!\,(g-1)!}\)</td><td>6</td></tr>
<tr><td>Фермионы</td><td>\(\dfrac{g!}{N!\,(g-N)!}\)</td><td>3</td></tr></tbody></table>

<h3>Бозоны держатся вместе, фермионы — порознь</h3>
<figure><svg viewBox="0 0 460 250">
<rect class="soft" x="30" y="30" width="180" height="180"/><rect class="soft" x="250" y="30" width="180" height="180"/>
<circle class="fill accent" cx="37" cy="189" r="0.7"/><circle class="fill accent" cx="37" cy="175" r="1.1"/><circle class="fill accent" cx="37" cy="162" r="1.3"/><circle class="fill accent" cx="37" cy="148" r="1.3"/>
<circle class="fill accent" cx="37" cy="134" r="1.2"/><circle class="fill accent" cx="37" cy="120" r="1.0"/><circle class="fill accent" cx="37" cy="106" r="0.8"/><circle class="fill accent" cx="51" cy="203" r="0.7"/>
<circle class="fill accent" cx="51" cy="189" r="2.0"/><circle class="fill accent" cx="51" cy="175" r="3.1"/><circle class="fill accent" cx="51" cy="162" r="3.7"/><circle class="fill accent" cx="51" cy="148" r="3.8"/>
<circle class="fill accent" cx="51" cy="134" r="3.5"/><circle class="fill accent" cx="51" cy="120" r="2.9"/><circle class="fill accent" cx="51" cy="106" r="2.1"/><circle class="fill accent" cx="51" cy="92" r="1.3"/>
<circle class="fill accent" cx="51" cy="78" r="0.6"/><circle class="fill accent" cx="65" cy="203" r="1.1"/><circle class="fill accent" cx="65" cy="189" r="3.1"/><circle class="fill accent" cx="65" cy="175" r="4.6"/>
<circle class="fill accent" cx="65" cy="162" r="5.4"/><circle class="fill accent" cx="65" cy="148" r="5.6"/><circle class="fill accent" cx="65" cy="134" r="5.1"/><circle class="fill accent" cx="65" cy="120" r="4.0"/>
<circle class="fill accent" cx="65" cy="106" r="2.8"/><circle class="fill accent" cx="65" cy="92" r="1.6"/><circle class="fill accent" cx="65" cy="78" r="0.6"/><circle class="fill accent" cx="78" cy="203" r="1.3"/>
<circle class="fill accent" cx="78" cy="189" r="3.7"/><circle class="fill accent" cx="78" cy="175" r="5.4"/><circle class="fill accent" cx="78" cy="162" r="6.4"/><circle class="fill accent" cx="78" cy="148" r="6.4"/>
<circle class="fill accent" cx="78" cy="134" r="5.7"/><circle class="fill accent" cx="78" cy="120" r="4.3"/><circle class="fill accent" cx="78" cy="106" r="2.7"/><circle class="fill accent" cx="78" cy="92" r="1.1"/>
<circle class="fill accent" cx="78" cy="65" r="0.6"/><circle class="fill accent" cx="78" cy="51" r="0.6"/><circle class="fill accent" cx="92" cy="203" r="1.3"/><circle class="fill accent" cx="92" cy="189" r="3.8"/>
<circle class="fill accent" cx="92" cy="175" r="5.6"/><circle class="fill accent" cx="92" cy="162" r="6.4"/><circle class="fill accent" cx="92" cy="148" r="6.3"/><circle class="fill accent" cx="92" cy="134" r="5.2"/>
<circle class="fill accent" cx="92" cy="120" r="3.5"/><circle class="fill accent" cx="92" cy="106" r="1.7"/><circle class="fill accent" cx="92" cy="78" r="1.1"/><circle class="fill accent" cx="92" cy="65" r="1.6"/>
<circle class="fill accent" cx="92" cy="51" r="1.3"/><circle class="fill accent" cx="106" cy="203" r="1.2"/><circle class="fill accent" cx="106" cy="189" r="3.5"/><circle class="fill accent" cx="106" cy="175" r="5.1"/>
<circle class="fill accent" cx="106" cy="162" r="5.7"/><circle class="fill accent" cx="106" cy="148" r="5.2"/><circle class="fill accent" cx="106" cy="134" r="3.9"/><circle class="fill accent" cx="106" cy="120" r="2.0"/>
<circle class="fill accent" cx="106" cy="92" r="1.7"/><circle class="fill accent" cx="106" cy="78" r="2.7"/><circle class="fill accent" cx="106" cy="65" r="2.8"/><circle class="fill accent" cx="106" cy="51" r="2.1"/>
<circle class="fill accent" cx="106" cy="37" r="0.8"/><circle class="fill accent" cx="120" cy="203" r="1.0"/><circle class="fill accent" cx="120" cy="189" r="2.9"/><circle class="fill accent" cx="120" cy="175" r="4.0"/>
<circle class="fill accent" cx="120" cy="162" r="4.3"/><circle class="fill accent" cx="120" cy="148" r="3.5"/><circle class="fill accent" cx="120" cy="134" r="2.0"/><circle class="fill accent" cx="120" cy="106" r="2.0"/>
<circle class="fill accent" cx="120" cy="92" r="3.5"/><circle class="fill accent" cx="120" cy="78" r="4.3"/><circle class="fill accent" cx="120" cy="65" r="4.0"/><circle class="fill accent" cx="120" cy="51" r="2.9"/>
<circle class="fill accent" cx="120" cy="37" r="1.0"/><circle class="fill accent" cx="134" cy="203" r="0.8"/><circle class="fill accent" cx="134" cy="189" r="2.1"/><circle class="fill accent" cx="134" cy="175" r="2.8"/>
<circle class="fill accent" cx="134" cy="162" r="2.7"/><circle class="fill accent" cx="134" cy="148" r="1.7"/><circle class="fill accent" cx="134" cy="120" r="2.0"/><circle class="fill accent" cx="134" cy="106" r="3.9"/>
<circle class="fill accent" cx="134" cy="92" r="5.2"/><circle class="fill accent" cx="134" cy="78" r="5.7"/><circle class="fill accent" cx="134" cy="65" r="5.1"/><circle class="fill accent" cx="134" cy="51" r="3.5"/>
<circle class="fill accent" cx="134" cy="37" r="1.2"/><circle class="fill accent" cx="148" cy="189" r="1.3"/><circle class="fill accent" cx="148" cy="175" r="1.6"/><circle class="fill accent" cx="148" cy="162" r="1.1"/>
<circle class="fill accent" cx="148" cy="134" r="1.7"/><circle class="fill accent" cx="148" cy="120" r="3.5"/><circle class="fill accent" cx="148" cy="106" r="5.2"/><circle class="fill accent" cx="148" cy="92" r="6.3"/>
<circle class="fill accent" cx="148" cy="78" r="6.4"/><circle class="fill accent" cx="148" cy="65" r="5.6"/><circle class="fill accent" cx="148" cy="51" r="3.8"/><circle class="fill accent" cx="148" cy="37" r="1.3"/>
<circle class="fill accent" cx="162" cy="189" r="0.6"/><circle class="fill accent" cx="162" cy="175" r="0.6"/><circle class="fill accent" cx="162" cy="148" r="1.1"/><circle class="fill accent" cx="162" cy="134" r="2.7"/>
<circle class="fill accent" cx="162" cy="120" r="4.3"/><circle class="fill accent" cx="162" cy="106" r="5.7"/><circle class="fill accent" cx="162" cy="92" r="6.4"/><circle class="fill accent" cx="162" cy="78" r="6.4"/>
<circle class="fill accent" cx="162" cy="65" r="5.4"/><circle class="fill accent" cx="162" cy="51" r="3.7"/><circle class="fill accent" cx="162" cy="37" r="1.3"/><circle class="fill accent" cx="175" cy="162" r="0.6"/>
<circle class="fill accent" cx="175" cy="148" r="1.6"/><circle class="fill accent" cx="175" cy="134" r="2.8"/><circle class="fill accent" cx="175" cy="120" r="4.0"/><circle class="fill accent" cx="175" cy="106" r="5.1"/>
<circle class="fill accent" cx="175" cy="92" r="5.6"/><circle class="fill accent" cx="175" cy="78" r="5.4"/><circle class="fill accent" cx="175" cy="65" r="4.6"/><circle class="fill accent" cx="175" cy="51" r="3.1"/>
<circle class="fill accent" cx="175" cy="37" r="1.1"/><circle class="fill accent" cx="189" cy="162" r="0.6"/><circle class="fill accent" cx="189" cy="148" r="1.3"/><circle class="fill accent" cx="189" cy="134" r="2.1"/>
<circle class="fill accent" cx="189" cy="120" r="2.9"/><circle class="fill accent" cx="189" cy="106" r="3.5"/><circle class="fill accent" cx="189" cy="92" r="3.8"/><circle class="fill accent" cx="189" cy="78" r="3.7"/>
<circle class="fill accent" cx="189" cy="65" r="3.1"/><circle class="fill accent" cx="189" cy="51" r="2.0"/><circle class="fill accent" cx="189" cy="37" r="0.7"/><circle class="fill accent" cx="203" cy="134" r="0.8"/>
<circle class="fill accent" cx="203" cy="120" r="1.0"/><circle class="fill accent" cx="203" cy="106" r="1.2"/><circle class="fill accent" cx="203" cy="92" r="1.3"/><circle class="fill accent" cx="203" cy="78" r="1.3"/>
<circle class="fill accent" cx="203" cy="65" r="1.1"/><circle class="fill accent" cx="203" cy="51" r="0.7"/><circle class="fill warm" cx="257" cy="134" r="0.8"/><circle class="fill warm" cx="257" cy="120" r="1.0"/>
<circle class="fill warm" cx="257" cy="106" r="1.2"/><circle class="fill warm" cx="257" cy="92" r="1.3"/><circle class="fill warm" cx="257" cy="78" r="1.3"/><circle class="fill warm" cx="257" cy="65" r="1.1"/>
<circle class="fill warm" cx="257" cy="51" r="0.7"/><circle class="fill warm" cx="271" cy="162" r="0.6"/><circle class="fill warm" cx="271" cy="148" r="1.3"/><circle class="fill warm" cx="271" cy="134" r="2.1"/>
<circle class="fill warm" cx="271" cy="120" r="2.9"/><circle class="fill warm" cx="271" cy="106" r="3.5"/><circle class="fill warm" cx="271" cy="92" r="3.8"/><circle class="fill warm" cx="271" cy="78" r="3.7"/>
<circle class="fill warm" cx="271" cy="65" r="3.1"/><circle class="fill warm" cx="271" cy="51" r="2.0"/><circle class="fill warm" cx="271" cy="37" r="0.7"/><circle class="fill warm" cx="285" cy="162" r="0.6"/>
<circle class="fill warm" cx="285" cy="148" r="1.6"/><circle class="fill warm" cx="285" cy="134" r="2.8"/><circle class="fill warm" cx="285" cy="120" r="4.0"/><circle class="fill warm" cx="285" cy="106" r="5.1"/>
<circle class="fill warm" cx="285" cy="92" r="5.6"/><circle class="fill warm" cx="285" cy="78" r="5.4"/><circle class="fill warm" cx="285" cy="65" r="4.6"/><circle class="fill warm" cx="285" cy="51" r="3.1"/>
<circle class="fill warm" cx="285" cy="37" r="1.1"/><circle class="fill warm" cx="298" cy="189" r="0.6"/><circle class="fill warm" cx="298" cy="175" r="0.6"/><circle class="fill warm" cx="298" cy="148" r="1.1"/>
<circle class="fill warm" cx="298" cy="134" r="2.7"/><circle class="fill warm" cx="298" cy="120" r="4.3"/><circle class="fill warm" cx="298" cy="106" r="5.7"/><circle class="fill warm" cx="298" cy="92" r="6.4"/>
<circle class="fill warm" cx="298" cy="78" r="6.4"/><circle class="fill warm" cx="298" cy="65" r="5.4"/><circle class="fill warm" cx="298" cy="51" r="3.7"/><circle class="fill warm" cx="298" cy="37" r="1.3"/>
<circle class="fill warm" cx="312" cy="189" r="1.3"/><circle class="fill warm" cx="312" cy="175" r="1.6"/><circle class="fill warm" cx="312" cy="162" r="1.1"/><circle class="fill warm" cx="312" cy="134" r="1.7"/>
<circle class="fill warm" cx="312" cy="120" r="3.5"/><circle class="fill warm" cx="312" cy="106" r="5.2"/><circle class="fill warm" cx="312" cy="92" r="6.3"/><circle class="fill warm" cx="312" cy="78" r="6.4"/>
<circle class="fill warm" cx="312" cy="65" r="5.6"/><circle class="fill warm" cx="312" cy="51" r="3.8"/><circle class="fill warm" cx="312" cy="37" r="1.3"/><circle class="fill warm" cx="326" cy="203" r="0.8"/>
<circle class="fill warm" cx="326" cy="189" r="2.1"/><circle class="fill warm" cx="326" cy="175" r="2.8"/><circle class="fill warm" cx="326" cy="162" r="2.7"/><circle class="fill warm" cx="326" cy="148" r="1.7"/>
<circle class="fill warm" cx="326" cy="120" r="2.0"/><circle class="fill warm" cx="326" cy="106" r="3.9"/><circle class="fill warm" cx="326" cy="92" r="5.2"/><circle class="fill warm" cx="326" cy="78" r="5.7"/>
<circle class="fill warm" cx="326" cy="65" r="5.1"/><circle class="fill warm" cx="326" cy="51" r="3.5"/><circle class="fill warm" cx="326" cy="37" r="1.2"/><circle class="fill warm" cx="340" cy="203" r="1.0"/>
<circle class="fill warm" cx="340" cy="189" r="2.9"/><circle class="fill warm" cx="340" cy="175" r="4.0"/><circle class="fill warm" cx="340" cy="162" r="4.3"/><circle class="fill warm" cx="340" cy="148" r="3.5"/>
<circle class="fill warm" cx="340" cy="134" r="2.0"/><circle class="fill warm" cx="340" cy="106" r="2.0"/><circle class="fill warm" cx="340" cy="92" r="3.5"/><circle class="fill warm" cx="340" cy="78" r="4.3"/>
<circle class="fill warm" cx="340" cy="65" r="4.0"/><circle class="fill warm" cx="340" cy="51" r="2.9"/><circle class="fill warm" cx="340" cy="37" r="1.0"/><circle class="fill warm" cx="354" cy="203" r="1.2"/>
<circle class="fill warm" cx="354" cy="189" r="3.5"/><circle class="fill warm" cx="354" cy="175" r="5.1"/><circle class="fill warm" cx="354" cy="162" r="5.7"/><circle class="fill warm" cx="354" cy="148" r="5.2"/>
<circle class="fill warm" cx="354" cy="134" r="3.9"/><circle class="fill warm" cx="354" cy="120" r="2.0"/><circle class="fill warm" cx="354" cy="92" r="1.7"/><circle class="fill warm" cx="354" cy="78" r="2.7"/>
<circle class="fill warm" cx="354" cy="65" r="2.8"/><circle class="fill warm" cx="354" cy="51" r="2.1"/><circle class="fill warm" cx="354" cy="37" r="0.8"/><circle class="fill warm" cx="368" cy="203" r="1.3"/>
<circle class="fill warm" cx="368" cy="189" r="3.8"/><circle class="fill warm" cx="368" cy="175" r="5.6"/><circle class="fill warm" cx="368" cy="162" r="6.4"/><circle class="fill warm" cx="368" cy="148" r="6.3"/>
<circle class="fill warm" cx="368" cy="134" r="5.2"/><circle class="fill warm" cx="368" cy="120" r="3.5"/><circle class="fill warm" cx="368" cy="106" r="1.7"/><circle class="fill warm" cx="368" cy="78" r="1.1"/>
<circle class="fill warm" cx="368" cy="65" r="1.6"/><circle class="fill warm" cx="368" cy="51" r="1.3"/><circle class="fill warm" cx="382" cy="203" r="1.3"/><circle class="fill warm" cx="382" cy="189" r="3.7"/>
<circle class="fill warm" cx="382" cy="175" r="5.4"/><circle class="fill warm" cx="382" cy="162" r="6.4"/><circle class="fill warm" cx="382" cy="148" r="6.4"/><circle class="fill warm" cx="382" cy="134" r="5.7"/>
<circle class="fill warm" cx="382" cy="120" r="4.3"/><circle class="fill warm" cx="382" cy="106" r="2.7"/><circle class="fill warm" cx="382" cy="92" r="1.1"/><circle class="fill warm" cx="382" cy="65" r="0.6"/>
<circle class="fill warm" cx="382" cy="51" r="0.6"/><circle class="fill warm" cx="395" cy="203" r="1.1"/><circle class="fill warm" cx="395" cy="189" r="3.1"/><circle class="fill warm" cx="395" cy="175" r="4.6"/>
<circle class="fill warm" cx="395" cy="162" r="5.4"/><circle class="fill warm" cx="395" cy="148" r="5.6"/><circle class="fill warm" cx="395" cy="134" r="5.1"/><circle class="fill warm" cx="395" cy="120" r="4.0"/>
<circle class="fill warm" cx="395" cy="106" r="2.8"/><circle class="fill warm" cx="395" cy="92" r="1.6"/><circle class="fill warm" cx="395" cy="78" r="0.6"/><circle class="fill warm" cx="409" cy="203" r="0.7"/>
<circle class="fill warm" cx="409" cy="189" r="2.0"/><circle class="fill warm" cx="409" cy="175" r="3.1"/><circle class="fill warm" cx="409" cy="162" r="3.7"/><circle class="fill warm" cx="409" cy="148" r="3.8"/>
<circle class="fill warm" cx="409" cy="134" r="3.5"/><circle class="fill warm" cx="409" cy="120" r="2.9"/><circle class="fill warm" cx="409" cy="106" r="2.1"/><circle class="fill warm" cx="409" cy="92" r="1.3"/>
<circle class="fill warm" cx="409" cy="78" r="0.6"/><circle class="fill warm" cx="423" cy="189" r="0.7"/><circle class="fill warm" cx="423" cy="175" r="1.1"/><circle class="fill warm" cx="423" cy="162" r="1.3"/>
<circle class="fill warm" cx="423" cy="148" r="1.3"/><circle class="fill warm" cx="423" cy="134" r="1.2"/><circle class="fill warm" cx="423" cy="120" r="1.0"/><circle class="fill warm" cx="423" cy="106" r="0.8"/>
<path class="dash" d="M30 210 L210 30 M250 210 L430 30"/>
<text x="38" y="20">симметричная ψ₊</text><text x="248" y="20">антисимметричная ψ₋</text>
<text x="200" y="230">x₁</text><text x="420" y="230">x₁</text><text x="6" y="40">x₂</text><text x="226" y="40">x₂</text>
</svg><figcaption>Плотность вероятности для двух частиц в яме, занятые состояния n = 1 и n = 2. Размер точки показывает |ψ(x₁, x₂)|². На диагонали x₁ = x₂ частицы находятся в одном месте.</figcaption></figure>
<p>Антисимметричная функция обязана равняться нулю при \(x_1=x_2\), симметричная там усилена вдвое по сравнению с произведением плотностей. Вычислим средний квадрат расстояния:</p>
<p>\[ \langle(x_1-x_2)^2\rangle_\pm=\langle x^2\rangle_a+\langle x^2\rangle_b-2\langle x\rangle_a\langle x\rangle_b\mp2|\langle a|x|b\rangle|^2. \]</p>
<p>Последний член называют обменным. Он выглядит как притяжение или отталкивание, хотя никакой силы нет: частицы не взаимодействуют. Если облака \(\varphi_a\) и \(\varphi_b\) не перекрываются, \(\langle a|x|b\rangle=0\), и различие исчезает. Поэтому электроны в далёких атомах можно считать различимыми и не писать определитель для всей Вселенной.</p>

<h3>Спин и обменное взаимодействие</h3>
<p>Полная функция электронов антисимметрична <b>по координатам и спинам вместе</b>. Для двух электронов возможны два варианта:</p>
<ul>
<li>синглет \(S=0\): спиновая часть антисимметрична, координатная симметрична;</li>
<li>триплет \(S=1\): спиновая часть симметрична, координатная антисимметрична.</li>
</ul>
<p>Включим кулоновское отталкивание \(V=e^2/4\pi\varepsilon_0r_{12}\). Хотя оно не зависит от спина, в первом порядке энергии различны:</p>
<div class="key"><p>\[ E_{S=0}=E_0+J+K,\qquad E_{S=1}=E_0+J-K \]</p></div>
<p>\[ J=\iint|\varphi_a(1)|^2V|\varphi_b(2)|^2dV_1dV_2,\qquad K=\iint\varphi_a^*(1)\varphi_b^*(2)V\varphi_b(1)\varphi_a(2)\,dV_1dV_2. \]</p>
<details><summary>Вывод</summary>
<p>Подставим \(\psi_\pm\) в среднее от \(V\). Раскрывая скобки, получим четыре слагаемых с множителем \(\frac12\). Два «прямых» равны \(J\) каждое: они отличаются только обозначением частиц, а \(V\) симметрично. Два «перекрёстных» равны \(K\) каждое и входят со знаком \(\pm\). Итого \(J\pm K\).</p>
<p>Для кулоновского отталкивания \(K\gt0\): это электростатическая энергия распределения \(\varphi_a^*\varphi_b\) с самим собой.</p>
</details>
<p>В триплете электроны реже оказываются рядом, поэтому отталкивание меньше. Выглядит так, будто энергия зависит от взаимной ориентации спинов: \(E=\text{const}-\dfrac{2K}{\hbar^2}\vec S_1\cdot\vec S_2\). Так возникают правило Хунда в атомах и ферромагнетизм. Магнитное взаимодействие самих спинов в тысячи раз слабее.</p>

<h3>Опыты, где видна неразличимость</h3>
<p><b>Рассеяние.</b> Пусть две одинаковые частицы сталкиваются в системе центра масс. Детектор под углом \(\theta\) не может отличить частицу, рассеянную на \(\theta\), от её партнёра, рассеянного на \(\pi-\theta\). Складываются амплитуды, а не вероятности:</p>
<p>\[ \frac{d\sigma}{d\Omega}=|f(\theta)\pm f(\pi-\theta)|^2. \]</p>
<p>Знак определяется симметрией координатной функции. Под углом \(90^\circ\) у бозонов без спина сечение вдвое больше суммы вероятностей \(2|f|^2\), а у фермионов в триплете равно нулю.</p>
<p><b>Фотоны на полупрозрачном зеркале.</b> Если два одинаковых фотона одновременно приходят с разных сторон, они всегда уходят вместе в одну сторону. Амплитуды «оба прошли» и «оба отразились» имеют разные знаки и гасят друг друга.</p>

<h3>Много фермионов: импульс Ферми</h3>
<p>Заполним состояния свободных электронов в объёме \(V\) от нуля вверх. На ячейку \((2\pi)^3/V\) в пространстве волновых векторов приходится два электрона с разными спинами. Шар радиуса \(k_F\) вмещает \(N=2\cdot\frac{4\pi k_F^3}{3}\cdot\frac{V}{(2\pi)^3}\) частиц, откуда</p>
<p>\[ k_F=(3\pi^2n)^{1/3},\qquad E_F=\frac{\hbar^2k_F^2}{2m}. \]</p>
<p>Даже при абсолютном нуле электроны движутся. Это создаёт давление, которое удерживает от сжатия белые карлики и вместе с кулоновскими силами определяет упругость металлов.</p>
<div class="note"><p><b>Типичная ошибка.</b> Говорить «первый электрон в состоянии a, второй в состоянии b». В \(\psi_-\) каждый электрон с вероятностью ½ находится и там, и там. Правильно: «состояния a и b заняты».</p></div>
<h3>Границы утверждений</h3>
<p>Вывод о множителе \(\pm1\) относится к трёхмерному пространству. В плоских системах возможны промежуточные варианты, и у квазичастиц в дробном квантовом эффекте Холла такое поведение обнаружено. Запись через один определитель точна только для невзаимодействующих частиц. Взаимодействие приводит к суперпозиции многих определителей.</p>
"""

register_lesson(
    slug="quantum.identical-particles",
    theory=THEORY,
    prerequisites=["quantum.operators", "quantum.angular-momentum-quantum", "quantum.many-electron"],
    outcomes=[
        "Строить симметричные и антисимметричные состояния нескольких частиц",
        "Подсчитывать число состояний бозонов и фермионов",
        "Объяснять обменное взаимодействие и связь спина с координатной функцией",
        "Вычислять энергию Ферми и предсказывать интерференцию при рассеянии одинаковых частиц",
    ],
    formulas=[
        {"formula_latex": r"\psi(2,1)=\pm\psi(1,2)", "description": "Плюс — бозоны, минус — фермионы"},
        {"formula_latex": r"\psi_\pm=\tfrac{1}{\sqrt2}[\varphi_a(1)\varphi_b(2)\pm\varphi_b(1)\varphi_a(2)]", "description": "Две частицы в разных одночастичных состояниях"},
        {"formula_latex": r"E=E_0+J\pm K", "description": "Прямая J и обменная K энергии: плюс для синглета, минус для триплета"},
        {"formula_latex": r"\frac{d\sigma}{d\Omega}=|f(\theta)\pm f(\pi-\theta)|^2", "description": "Рассеяние одинаковых частиц при симметричной или антисимметричной координатной функции"},
        {"formula_latex": r"k_F=(3\pi^2n)^{1/3},\quad E_F=\frac{\hbar^2k_F^2}{2m}", "description": "Импульс и энергия Ферми для частиц со спином ½, n — концентрация"},
    ],
    examples=[
        {
            "title": "Три частицы на трёх уровнях",
            "task": r"<p>Три невзаимодействующие частицы размещают по трём одночастичным состояниям с энергиями \(0,\varepsilon,2\varepsilon\). Сколько состояний всей системы существует для различимых частиц, бозонов без спина и одинаково поляризованных фермионов? Сколько состояний имеют энергию \(3\varepsilon\)?</p>",
            "solution": r"""<p>Всего: различимые \(3^3=27\); бозоны \(\frac{5!}{3!\,2!}=10\); фермионы \(\frac{3!}{3!\,0!}=1\).</p>
<p>Энергию \(3\varepsilon\) дают наборы заполнений \((n_0,n_1,n_2)=(1,1,1)\) и \((0,3,0)\).</p>
<p>Различимые: \(3!=6\) способов для первого набора и 1 для второго, всего 7. Бозоны: каждый набор — одно состояние, всего 2. Фермионы: только \((1,1,1)\), одно состояние.</p>
<p>Делить 27 на \(3!\), как в классической статистике, нельзя: \(27/6=4{,}5\) не равно ни 10, ни 1. Такое деление годится, лишь когда состояний намного больше, чем частиц.</p>""",
        },
        {
            "title": "Расстояние между частицами в яме",
            "task": r"<p>Две одинаковые частицы без взаимодействия находятся в бесконечно глубокой яме ширины \(L\), заняты состояния \(n=1\) и \(n=2\). Найдите \(\sqrt{\langle(x_1-x_2)^2\rangle}\) для симметричной и антисимметричной координатной функции. Дано: \(\langle x^2\rangle_n=L^2\left(\frac13-\frac{1}{2\pi^2n^2}\right)\), \(\langle1|x|2\rangle=-\frac{16L}{9\pi^2}\).</p>",
            "solution": r"""<p>По симметрии \(\langle x\rangle_n=L/2\). В единицах \(L^2\):</p>
<p>\[ \langle x^2\rangle_1=0{,}2827,\quad\langle x^2\rangle_2=0{,}3207,\quad 2\langle x\rangle_1\langle x\rangle_2=0{,}5,\quad 2|\langle1|x|2\rangle|^2=0{,}0649. \]</p>
<p>\[ \langle(x_1-x_2)^2\rangle_\pm=0{,}1033\mp0{,}0649. \]</p>
<p>Для симметричной функции расстояние \(\sqrt{0{,}0384}\,L\approx0{,}20L\), для антисимметричной \(\sqrt{0{,}1682}\,L\approx0{,}41L\). Для различимых частиц было бы \(0{,}32L\). Разница двукратная, хотя силы между частицами нет.</p>""",
        },
    ],
    questions=[
        {"text": "Ядро гелия-4 вместе с двумя электронами образует атом. Бозон это или фермион?",
         "options": ["Фермион, потому что электроны — фермионы", "Бозон: шесть фермионов вместе", "Ни то ни другое", "Зависит от температуры"],
         "correct_index": 1, "explanation": "2 протона + 2 нейтрона + 2 электрона = 6. Перестановка двух атомов меняет знак шесть раз, то есть не меняет. У гелия-3 частиц пять, это фермион."},
        {"text": "Два электрона находятся в синглетном спиновом состоянии. Какова координатная часть их волновой функции?",
         "options": ["Антисимметричная", "Любая", "Равная нулю", "Симметричная"],
         "correct_index": 3, "explanation": "Синглет антисимметричен по спинам. Чтобы вся функция была антисимметричной, координатная часть должна быть симметричной."},
        {"text": "В чём причина разницы энергий синглета и триплета в возбуждённом гелии?",
         "options": ["В разной средней энергии кулоновского отталкивания", "В магнитном притяжении спинов",
                     "В разной массе электронов", "В гравитации"],
         "correct_index": 0, "explanation": "Антисимметричная координатная функция триплета держит электроны дальше друг от друга, и отталкивание меньше. Магнитное взаимодействие спинов намного слабее."},
        {"text": "Можно ли считать различимыми два электрона в атомах, удалённых на 1 м?",
         "options": ["Нет, антисимметризация меняет их энергию", "Да, если покрасить один из атомов",
                     "Да: функции не перекрываются, и обменные члены равны нулю", "Нет, один из них станет бозоном"],
         "correct_index": 2, "explanation": "Антисимметричная запись остаётся верной, но все её следствия, отличающие её от простой, пропорциональны перекрытию."},
        {"text": "Под каким углом в системе центра масс рассеяние двух одинаковых фермионов в триплетном состоянии заведомо невозможно?",
         "options": ["0°", "45°", "90°", "180°"],
         "correct_index": 2, "explanation": r"При \(\theta=90^\circ\) амплитуды \(f(\theta)\) и \(f(\pi-\theta)\) равны, а их разность — нуль."},
        {"text": "Концентрацию электронов в металле увеличили в 8 раз. Как изменится энергия Ферми?",
         "options": ["Увеличится в 4 раза", "Увеличится в 8 раз", "Увеличится в 2 раза", "Не изменится"],
         "correct_index": 0, "explanation": r"\(E_F\propto n^{2/3}\), а \(8^{2/3}=4\)."},
    ],
    problems=[
        {"id": "five-electrons", "difficulty": 1,
         "text": r"Пять невзаимодействующих электронов находятся в одномерной бесконечно глубокой яме шириной 1 нм. Энергия нижнего уровня \(E_1=0{,}376\ \text{эВ}\), \(E_n=n^2E_1\). Найдите наименьшую энергию системы.",
         "answer": 19 * 0.376, "unit": "эВ",
         "hints": ["На каждом уровне помещаются два электрона с противоположными спинами.", "Заполнение: 2, 2, 1."],
         "solution": r"<p>\[ E=(2\cdot1+2\cdot4+1\cdot9)E_1=19\cdot0{,}376\approx7{,}14\ \text{эВ} \]</p><p>Пять бозонов собрались бы на нижнем уровне с энергией \(5E_1=1{,}88\ \text{эВ}\).</p>"},
        {"id": "fermi-copper", "difficulty": 2,
         "text": r"Концентрация электронов проводимости в меди \(8{,}5\cdot10^{28}\ \text{м}^{-3}\). Найдите энергию Ферми в модели свободных электронов. \(\hbar=1{,}055\cdot10^{-34}\ \text{Дж}\cdot\text{с}\), \(m=9{,}11\cdot10^{-31}\ \text{кг}\), \(1\ \text{эВ}=1{,}602\cdot10^{-19}\ \text{Дж}\).",
         "answer": 1.055e-34**2 * (3 * math.pi**2 * 8.5e28) ** (2 / 3) / (2 * 9.11e-31 * 1.602e-19), "unit": "эВ",
         "hints": [r"\(k_F=(3\pi^2n)^{1/3}\)", r"\(E_F=\hbar^2k_F^2/2m\)"],
         "solution": r"<p>\[ k_F=(3\pi^2\cdot8{,}5\cdot10^{28})^{1/3}\approx1{,}36\cdot10^{10}\ \text{м}^{-1},\qquad E_F=\frac{\hbar^2k_F^2}{2m}\approx7{,}06\ \text{эВ}. \]</p><p>Тепловая энергия при комнатной температуре 0,025 эВ ничтожна по сравнению с этой, поэтому электроны металла почти не участвуют в теплоёмкости.</p>"},
        {"id": "helium-exchange", "difficulty": 2,
         "text": r"Уровни гелия с конфигурацией 1s2s лежат на 19,82 эВ (триплет) и 20,62 эВ (синглет) выше основного. Найдите обменный интеграл \(K\) в первом порядке теории возмущений.",
         "answer": (20.62 - 19.82) / 2, "unit": "эВ",
         "hints": ["Запишите обе энергии через J и K.", "Вычтите одну из другой."],
         "solution": r"<p>\[ E_{S=0}-E_{S=1}=(J+K)-(J-K)=2K,\qquad K=\frac{20{,}62-19{,}82}{2}=0{,}40\ \text{эВ}. \]</p>"},
        {"id": "neutron-ninety", "difficulty": 3,
         "text": r"Сталкиваются два неполяризованных пучка нейтронов. Амплитуда рассеяния \(f(\theta)\) не зависит от спинов. Во сколько раз сечение под углом \(90^\circ\) в системе центра масс отличается от значения \(|f(\theta)|^2+|f(\pi-\theta)|^2\) для различимых частиц? Найдите отношение.",
         "answer": 0.5, "unit": "",
         "hints": ["Все четыре спиновых состояния пары равновероятны: три триплетных и одно синглетное.",
                   "В синглете координатная функция симметрична, в триплете — антисимметрична."],
         "solution": r"""<p>При \(\theta=90^\circ\) обозначим \(f=f(90^\circ)\).</p>
<p>\[ \frac{d\sigma}{d\Omega}=\frac14|f+f|^2+\frac34|f-f|^2=|f|^2. \]</p>
<p>Для различимых частиц было бы \(2|f|^2\). Отношение равно 0,5.</p>"""},
    ],
)
