## The Cold Aisle

Priya Raghunathan had been driving for six hours when the check-engine light came on, somewhere west of Wendover, where Interstate 80 runs so straight across the salt flats that the road seems less built than drawn. She glanced at the light, then at the phone clipped to the dash, which showed 4:42 p.m. and a single bar of signal, and decided the light could wait. The rented Tahoe had 61,000 miles on it and smelled of somebody else's french fries. It would get her to Reno or it wouldn't.

She had left Salt Lake City before lunch with a duffel bag, a laptop, and a hardware security key on a lanyard under her shirt. She had not told anyone at Larkspur where she was going. That was the part that kept circling back on her, mile after mile, past Knolls and the Bonneville rest stop and the billboards for casinos that were still ninety minutes away. Three years earlier she had been employee number fourteen. Now there were two hundred and six of them, a Series C that valued the company at $1.9 billion, and a founder who quoted Marcus Aurelius at all-hands meetings. And she was driving across Nevada because she no longer trusted the company's own VPN.

The phone buzzed. Marcus Oyelaran, the caller ID said, over the photo she had taken of him at the launch party, grinning under a paper hat.

"Where are you?" he said. No hello.

"On the road. Dentist ran long."

"Priya." He let her name sit there. "Tomás says you pulled the access logs for Building C last night. All of them. Ninety days."

"I'm the on-call lead this week. Pulling logs is the job."

"At 3:17 in the morning?"

"That's when the pager goes off, Marcus. Nobody ever has an outage at two in the afternoon." She kept her voice light. Ahead of her a double-trailer freight truck drifted onto the rumble strip and corrected. "Is there a problem?"

"No problem. Just loop me in. We've got the Halvorsen people coming Thursday for due diligence, and I don't want anything weird in the audit trail." He paused, and she could hear a keyboard. "Dentist in Salt Lake, huh?"

"Best one I've found," she said, and hung up before he could ask anything else.

What she had found at 3:17 a.m. was not an outage. It was a pattern, and it had taken her three nights to be sure she wasn't imagining it. Larkspur's product was a language model called Meridian, currently at version 4.2, and the weights for Meridian, some 340 gigabytes of them, lived on a cluster in a leased data center east of Sparks, in the high-desert industrial park where half the tech industry kept its machines. The weights were the company. Everything else, the offices on South Temple, the kombucha tap, the logo, was decoration. And for the past nine weeks, every Tuesday and Friday between 2:00 and 4:00 a.m. Pacific, a storage node in row 12 had been sending traffic to an address that did not belong to Larkspur, in pieces small enough to stay under every alert threshold she herself had written.

Forty megabytes a minute, for two hours, twice a week. She had done the arithmetic on a napkin at a diner in Tooele. At that rate, a full copy would take about thirty-five weeks. Whoever it was had been patient, and whoever it was needed six more months of nobody looking.

She stopped for gas in Elko at a quarter past six, paid $58.40 in cash, and bought a prepaid phone and a bag of pistachios from a clerk whose name tag said Darlene. In the parking lot she called the only person she was sure of.

"Chen," the voice said.

"Wei, it's me. Don't say my name."

"Okay." Wei-Lin Chen had been her roommate at Georgia Tech and was now an assistant U.S. attorney in Sacramento, a fact that Priya had never once found useful until this week. "You sound like you're standing in a wind tunnel."

"I'm in Elko. Listen. Hypothetically, if an employee discovered that her company's trade secrets were being copied out the back door, and she wasn't sure who inside was doing it, who does she call?"

"Hypothetically, she calls her general counsel."

"And if the general counsel's badge is one of three that opened the cage on the nights in question?"

There was a long silence. A pickup pulled in beside her towing a horse trailer, and a girl of about ten climbed out and stared at the Tahoe as though it had done something wrong.

"Then she writes down everything she knows," Wei-Lin said slowly, "with dates and times, and she doesn't touch anything else. She doesn't play detective. She calls the FBI field office in Las Vegas, and she asks for the cyber squad. I can give you a name. Are you safe?"

"I'm fine. I'm eating pistachios."

"Priya."

"You said my name."

"Go home," Wei-Lin said. "Please."

But home was not where the evidence was. The network logs could be edited by anyone with root access, and at least eleven people had it. What couldn't be edited, not easily, was the hardware itself. The management controller on node 12-07 kept its own record in flash memory, and the firmware on those boards, version 2.8.3, had a bug she knew well, because she had filed the ticket. It never rotated its logs. Every connection since the day the machine was racked would still be there, if she could get a serial cable into it for ten minutes.

She reached the industrial park a little after ten. At night the data centers looked like nothing at all, a line of windowless beige boxes behind chain-link, each the size of an aircraft hangar, humming. Coyote Springs Colocation, Building C. She had been here exactly twice. The guard at the gate was a heavyset man in his sixties with a gray mustache and a paperback Western folded open on the desk.

"Evening," he said. "You're not on my list."

"I wouldn't be. Emergency maintenance." She held up her badge. "Priya Raghunathan, Larkspur Systems. We've got a storage node throwing errors, and if it dies before morning I get to explain it to a very unhappy man in a quarter-zip."

He studied the badge, then her, without hurry. His own tag read D. Hutchins. "Larkspur's popular tonight," he said. "Your other fella came through about forty minutes ago."

She felt the cold go down through her like a dropped stone. "Which other fella?"

Hutchins turned the visitor log around so she could read it. The handwriting was small and square, the handwriting of an engineer. Tomás Villanueva, 9:22 p.m., cage 4.

Tomás, who had told Marcus about the logs. Tomás, who had taught her how to rack a server, who kept a framed photo of his twin daughters next to his monitor, who was supposed to be in Salt Lake City tonight, three desks from hers.

"He's my backup," she heard herself say. "Guess he beat me here."

"Guess so." Hutchins slid a visitor sticker across the counter and buzzed the inner door. "Cold in there. Sixty-four degrees, they tell me. You want to borrow a jacket?"

"I'm all right. Thank you, Dale."

"It's Dwight," he said mildly, and went back to his book.

The mantrap closed behind her and the second door opened onto the roar of the fans. Row after row of black cabinets ran back into the dimness, blue and green lights blinking like a city seen from a plane. Cage 4 was at the far end of the cold aisle, two hundred feet away. Its door was standing open. Someone had propped it with a red toolbox, and on the raised floor in front of row 12 a laptop sat open and unattended, its screen still lit.

Priya took the serial cable out of her bag, wound it once around her fist, and started walking.

## What the Ground Keeps

They buried Harold Lindqvist on the second Saturday of June, in the Lutheran cemetery on the hill above Alder Creek, Iowa, with the corn knee-high in every direction and a wind coming up from the south that kept lifting the edge of the green carpet the funeral home had laid around the grave. He had been eighty-one. He had farmed the same 320 acres for fifty-six of those years, and his father had farmed them before him, and it was generally agreed in town that he had died the way he would have wanted, which is to say suddenly, in the machine shed, with a grease gun in his hand.

Ruth stood between her brother and her brother's wife and tried to listen to Pastor Amundson. She had flown in from Seattle on Thursday night, rented a car in Cedar Rapids, and driven two hours north in the dark with the windows down, and the smell of the fields had done something to her that she had not prepared for. She was forty-three years old. She was a partner in a firm that designed hospitals. She had not lived in this county since she was eighteen, and still, when the pastor said "this good earth," she had to look down at her shoes.

"He'd have hated the carpet," Gary said out of the side of his mouth.

"He'd have hated the whole production."

"He'd have wanted to know what it cost."

"Sixty-eight hundred dollars," said Denise, on Gary's other side, without turning her head. "Not counting the lunch." Denise kept the books for the farm and for the Alder Creek Co-op both, and there was not a number in the township she didn't know.

Afterward there was ham on buns in the church basement, and seven kinds of bars, and coffee from the big aluminum urn that had been serving funerals since before Ruth was born. She shook hands for an hour and a half. Dr. Okafor, who had come to the clinic from Lagos by way of Minneapolis in 1998 and had since delivered half the people in the room. The Schroeder brothers, Vern and Lyle, in identical tan sport coats, who farmed 2,400 acres on the other side of County Road W14 and who each held her hand a beat too long.

"Your dad was a fine man," Vern said. "A fine neighbor."

"Whenever you kids are ready to talk," Lyle said. "No rush at all."

"We're not kids, Lyle," said Gary, and smiled so that it could be taken either way.

It was nearly four o'clock when the three of them got back to the house. Ruth changed into jeans and an old Alder Creek Wildcats sweatshirt she found in the bottom drawer of her bedroom dresser, exactly where she had left it in 2001, and walked out to the machine shed by herself. The John Deere 4440 that her father had bought new in 1979 and refused, on principle, to replace stood with its hood up. His reading glasses were on the workbench, folded on top of a parts catalog. She picked them up and put them down again.

Gary found her there. He had taken off his tie and was carrying two cans of beer by their rims in one hand.

"Schroeders are offering fourteen-five an acre," he said. "Lyle called me Tuesday. Dad wasn't even at the funeral home yet."

Ruth did the multiplication without wanting to. "That's four point six million dollars."

"Four point six four. Denise ran it." He handed her a beer and leaned against the tractor's rear tire. "Half is yours. That's how the will reads. Jim Kowalczyk's got it at his office. We go in Monday at ten."

"And what do you want to do?"

He didn't answer right away. Through the open door she could see the windbreak her grandfather had planted, and beyond it the bean field running down toward the creek. Gary was fifty. He had stayed. He had come home from two years at Iowa State and gone to work beside their father and had not, as far as Ruth knew, taken a vacation longer than four days since the Clinton administration.

"I want to farm it," he said finally. "I can't buy you out, though. Not at fourteen-five. The bank would laugh me out of the building. Corn's at four-ten. You know what I cleared last year, after inputs and the note on the combine? Thirty-one thousand dollars. Caleb makes more than that at the distribution center in Waverly, and he's twenty-two."

"I'm not asking you to buy me out."

"You will, though. Maybe not today." He said it without heat. "You've got a life out there, Ruthie. I'm not mad about it. I was mad about it for about ten years, and then I got tired."

She wanted to say that it wasn't that simple, and found she couldn't think of a single way in which it wasn't. They drank their beer. A barn swallow came in under the eaves and went out again.

"You going to that thing tonight?" Gary asked.

"What thing?"

"Your reunion. It's the twenty-fifth. VFW hall, seven o'clock, twenty dollars at the door, cash bar." He almost grinned. "Tyrone Beckett's on the committee."

"I just buried my father."

"Dad would've told you to go. He'd have said you already paid for the plane ticket."

So at a quarter past seven she parked the rental car on Main Street between a pickup and a minivan and sat for a minute with her hands on the wheel. The VFW hall had a banner over the door, WELCOME CLASS OF 2001, and through the windows she could see crepe paper in orange and black. There had been fifty-eight of them at graduation. She counted maybe thirty heads.

Inside it was loud and warm, and a woman she had once played clarinet beside shrieked her name and hugged her and said how sorry, how sorry they all were about Harold. Someone put a plastic cup of white wine in her hand. Brenda Nguyen, who had been valedictorian and was now a pharmacist in Dubuque, told her that the old high school was closing in two years, consolidated with Fairmont, and that the Wildcats would become the Fairmont-Alder Creek Titans, which everyone agreed was an insult.

Then Tyrone was standing in front of her, heavier through the shoulders and gray at the temples, wearing a name tag as if anyone in the room needed one. He had been the only Black kid in their class, the son of the man who managed the grain elevator, the fastest quarter-miler the conference had ever seen. He was the large-animal vet now. He had been out to her father's place, he told her, just in April, for a heifer with a bad hoof.

"He talked about you the whole time," Tyrone said. "The hospital in Spokane. He had a picture of it on his phone. He couldn't make it bigger, he kept pinching at it the wrong way, but he had it."

Ruth laughed, and then to her horror she was crying, there in the VFW hall under the crepe paper, with a Bon Jovi song playing and thirty people politely not looking.

"Come on," Tyrone said. He took the cup out of her hand and set it on a table. "Let's get some air. I'll show you my truck. It's got 240,000 miles on it and a calf puller in the back seat. You'll be very impressed."

Outside the wind had died, and the sky over the Co-op's elevator had gone the color of a peach. Somewhere a mile off, someone was still cultivating; she could hear the engine rise and fall. She knew that sound the way she knew her own name. She stood on the sidewalk of the town she had left, beside a man she had once promised to write to and hadn't, and understood that on Monday at ten, in Jim Kowalczyk's office, she was going to have to decide what kind of person she was.

"He said one other thing," Tyrone said. "Your dad. He said, 'Ruth'll do right by her brother. She always took her time, but she always got there.'"

"He never said anything like that to me."

"No," Tyrone agreed. "I don't suppose he did."

## Ninety Feet From Somewhere

On the second Sunday of September, with the temperature at 84 degrees and a thunderstorm stacking up over the Blue Ridge, the Asheville Hellbenders took the field for the 132nd and last time this season in front of 3,412 paying customers, a man in a foam salamander costume, and a scout from the Baltimore organization who sat behind home plate with a radar gun and did not smile once in nine innings. The Hellbenders were 69 and 62. They were one game out of the final playoff spot in the High-A Carolina-Appalachian League with one to play. Almost nobody on the roster would be here next year, and that, more or less, is the point.

Minor-league baseball is a business built on the idea of leaving. The players want to leave for Double-A, then Triple-A, then the big club. The coaches want to leave for the same places. Even the general manager, a brisk 34-year-old named Shannon O'Dell who sells the outfield-wall advertising herself and once drove the team bus for forty miles when the driver got food poisoning, allows that she would listen if a major-league front office called. "You love it," she told me in her office under the first-base stands, where a window unit rattled against the heat, "and you also keep your résumé current. Both things are true."

I spent most of this summer with the Hellbenders, at home at McCready Field and on the road in Greenville, Rome, Bowling Green, and Winston-Salem, trying to understand what a season is like at this level, three rungs below the majors, where the minimum salary is $27,300 a year and the postgame meal is frequently a tray of baked ziti. What I found was a team that was better than its record and stranger than its box scores, held together by a 58-year-old manager who has not spent a summer at home in Puerto Rico since 1987.

His name is Luis Carrasquillo, and everyone calls him Papo. He was a utility infielder who got 211 at-bats in the big leagues across three seasons, hit .236, and has been managing in the minors for twenty-two years. He keeps the lineup card in his back pocket and a rosary in the front one. He has a rule that no player may look at a phone in the dugout, and a second rule, less formal, that nobody mentions the standings before the seventh inning.

"These kids, they know their exit velocity, their spin rate, their launch angle," he said one afternoon in July, hitting ground balls to a pair of infielders with a bat so old the label had worn off. "Good. That's fine. I ask them, how many outs? Sometimes they got to think about it."

The kid everyone comes to see is Jaylen Whitfield, the shortstop, who turned 20 in May. Whitfield was the ninth overall pick in last year's draft out of a high school in Stockbridge, Georgia, and signed for $5.2 million, which makes him, by a wide margin, the wealthiest person in the clubhouse. He drives a six-year-old Honda Accord. He is six foot three, hits left-handed, and went into the final weekend batting .287 with 19 home runs, 31 stolen bases, and an on-base-plus-slugging percentage of .861, numbers that had the prospect websites arguing about whether he was the fourth-best or the sixth-best player in the minors.

He also made 27 errors, most of them on throws, and on a Tuesday night in June against the Rome Emperors he made three in a single inning and then struck out with the bases loaded to end the game. I watched him sit at his locker afterward for a long time with a towel over his head. Kenji Morimoto, the oldest player on the team, sat down next to him and said something I couldn't hear. Whitfield laughed under the towel.

Morimoto is the other reason to pay attention. He is 31, a right-hander from Torrance, California, who pitched 44 games in the majors before his elbow came apart in the spring of 2025. He had Tommy John surgery, then a second procedure to move a nerve, and the organization sent him to Asheville in May on what is called a rehabilitation assignment and what he calls "my semester abroad." His fastball, once 97 miles an hour, now sits at 92. He has compensated by learning a changeup from a 22-year-old Dominican teammate, Wilfredo Peña, in exchange for English lessons conducted largely through episodes of a cooking show.

I asked Morimoto later what he had said to Whitfield that night. We were on the bus, somewhere on Interstate 26 at 1:40 in the morning, most of the team asleep with their hoods up.

"I told him I once gave up three home runs in a row in the Bronx on national television, and my mother called from Torrance to ask if I was feeling all right," he said. "Then I told him nobody will remember this game by Friday, including him. That's the gift of 132 games. There's always a Friday."

The bus rides are the texture of the life. The longest trip in the league, Asheville to Bowling Green, Kentucky, takes five hours and forty minutes if the traffic through Knoxville cooperates. The players get $30 a day in meal money on the road. They sleep two to a room at hotels chosen for their nearness to the interstate, and a surprising amount of their conversation concerns which exits have a Waffle House. The trainer, Dr. Anjali Deshpande, who has a doctorate in physical therapy from the University of Pittsburgh, spends the rides walking the aisle with a bag of ice packs and a tablet full of workload charts. The radio announcer, a 26-year-old named Colby Reuter, does his own engineering, sells his own ads, and updates the team's accounts on three social-media platforms between innings.

Then there is the park. McCready Field opened in 1924 and seats 4,100. The right-field fence is only 297 feet from home plate but stands 36 feet high, and behind it a wooded hillside rises so steeply that home runs are sometimes retrieved by neighborhood children with dogs. On Thursdays, beer is two dollars. On Fridays there are fireworks. O'Dell told me the franchise drew 214,000 fans this year, up 6 percent, and that concessions account for more revenue than tickets. The best-selling item is a pimento cheese hot dog called the Appalachian. The second is a hat.

By the final weekend, the arithmetic had turned unkind. The Hellbenders won on Friday, 7 to 2, behind six scoreless innings from Morimoto, and lost on Saturday when a reliever walked in the go-ahead run in the ninth. That left Sunday. They needed to win and they needed Greenville to lose, and at 4:15 p.m., as Whitfield came to bat in the bottom of the eighth with a man on second and the score tied at 3, the out-of-town scoreboard showed Greenville ahead by five.

He knew. Everyone knew; Papo's rule had expired an inning earlier. The scout from Baltimore raised his radar gun out of habit. The first pitch was a slider in the dirt. The second was a fastball, 95 on the stadium display, and Whitfield hit it on a line over the 36-foot fence, over the billboard for a supermarket chain, and into the trees, where it has presumably since been found by a dog.

They won, 5 to 3. Greenville won too. The season ended an hour later with handshakes, garbage bags full of laundry, and a clubhouse attendant collecting keys.

Whitfield will start next season in Double-A, and nobody expects him to finish it there. Morimoto's contract was purchased by the big-league club two days after the finale; he pitched a clean inning in Anaheim that weekend, and his mother did not need to call. Papo Carrasquillo went home to Bayamón for the winter, where he coaches a team of teenagers and where, he says, nobody knows their spin rate.

"You going to come back next year?" I asked him on the last night, while the grounds crew pulled the tarp against the storm that had finally arrived.

He looked at me as though I had asked whether he planned to keep breathing. "Somebody's got to tell them how many outs," he said.

## A Lock That Wouldn't Turn

For forty years, the protein at the center of Walter Brzezinski's cancer was known among researchers by a single discouraging word: undruggable. The protein is called KRAS, and a mutated form of it drives roughly nine out of ten cases of pancreatic cancer, along with a large share of lung and colon tumors. Biologists have understood what it does since 1982. What they could not do, for most of the decades since, was find a place on its smooth, nearly featureless surface where a drug molecule might take hold.

"It was like being handed a lock with no keyhole," says Dr. Amara Nwosu, an oncologist at the Lakeshore Cancer Institute in Cleveland. "We knew exactly which door we needed to open. We just had nowhere to put the key."

Brzezinski, a 67-year-old retired pipefitter from Erie, Pennsylvania, knew none of this in October 2024, when a CT scan ordered for stubborn back pain found a 3.4-centimeter mass in the head of his pancreas and a scattering of spots on his liver. The diagnosis was stage IV pancreatic adenocarcinoma. His first oncologist told him, gently, that with standard chemotherapy the median survival was a little under a year.

"I asked her what 'median' meant," he recalls. "She said half the people do better and half do worse. I said, well, which half am I? She said she didn't know. I appreciated that she didn't know."

Twenty months later, Brzezinski is still taking his aluminum boat out on Presque Isle Bay for walleye, and he is one of 412 patients whose experience makes up HARBOR-3, a Phase 3 clinical trial of an experimental pill called velorasib. The results were presented on June 1 at the annual meeting of the American Society of Clinical Oncology in Chicago, to a ballroom so crowded that the fire marshal closed the doors. Patients who took velorasib along with chemotherapy lived a median of 14.3 months. Those who received chemotherapy and a placebo lived 9.1 months. At the two-year mark, 23 percent of the velorasib group were alive, compared with 7 percent of the others.

To anyone outside oncology, five extra months may not sound like a revolution. Inside the field, where pancreatic cancer has defeated one promising compound after another and the five-year survival rate has crept from 6 percent to 13 percent over two decades, the reaction was closer to astonishment. "I've been going to that meeting since 1996," Nwosu says. "I had never heard applause in the middle of a slide before."

Understanding why requires a short tour of the molecule. KRAS is a switch. In a healthy cell it flips on when the cell receives a signal to grow, passes that message along, and then flips itself off, a cycle that takes a fraction of a second. The gene that carries the instructions for the protein is prone to a particular typo: at position 12 in the chain of 189 amino acids, a glycine is swapped for something else. In pancreatic cancer the replacement is most often aspartic acid, a mutation written in shorthand as G12D. The altered switch jams in the on position. The cell divides, and divides, and does not stop.

The first crack in the problem came in 2013, when a laboratory in San Francisco discovered a shallow groove on a different KRAS mutant that opened only briefly, as the protein flexed. Drugs aimed at that groove reached lung cancer patients in 2021. But the G12D version lacked the chemical handle those drugs relied on, and it took another generation of chemistry to find a way in. Velorasib was designed at Tidewater Therapeutics, a company of about 300 people in Cambridge, Massachusetts, by a team led by a medicinal chemist named Rafael Montoya. He says the group synthesized more than 4,000 candidate molecules before arriving at the one that worked, known internally as TW-1187.

"Compound 1,186 was terrific in a dish and fell apart in a mouse's liver in about twelve minutes," Montoya says. "People think discovery is a eureka moment. It's mostly a spreadsheet."

A drug that works in mice is still years from a pharmacy shelf, and the path it travels is designed to be slow. Phase 1 trials, usually involving a few dozen volunteers, ask whether a compound is safe and at what dose. Phase 2 looks for early signs that it shrinks tumors. Phase 3, the expensive and decisive step, asks the only question regulators finally care about: do patients who get the drug do better than patients who don't?

HARBOR-3 enrolled its participants at 94 hospitals in 11 countries between March 2023 and December 2024. A computer assigned each patient at random to one of two groups, and neither the patients nor their doctors knew who was swallowing 600 milligrams of velorasib twice a day and who was swallowing a look-alike tablet of starch. That design, called double-blind, exists because hope distorts judgment. Doctors who believe in a drug read scans more generously; patients who believe they are getting it report feeling better.

"Randomization is the single most important invention in the history of medicine, and I'll argue with anybody about that," says Dr. Hye-jin Park, a biostatistician at Emory University who served on the trial's independent monitoring board. Her committee was the only group permitted to look at the unblinded data while the study was running. In January, at a planned interim analysis, its members saw that the gap between the two arms had crossed a threshold set in advance, and they recommended that patients on placebo be offered the real drug.

The statistic researchers care most about is the hazard ratio, which in HARBOR-3 was 0.61. Roughly, at any given moment during the study, a patient on velorasib was 39 percent less likely to die than a patient in the comparison group. The odds that a difference so large arose by chance were less than one in a thousand.

The drug is not gentle. About 40 percent of patients who took it developed a rash, and nearly a third had diarrhea severe enough to need treatment. Eleven percent stopped because of side effects, including elevated liver enzymes. Brzezinski lost his sense of taste for most of last winter. "Everything was cardboard," he says. "My wife made pierogi at Christmas and I cried, and not because they were good."

Nor is it a cure. In most patients the cancer eventually learns its way around the blockade, often by making extra copies of the KRAS gene itself or by rerouting growth signals through a neighboring pathway. The median time before tumors began growing again was 7.9 months. Dr. Samuel Achterberg, a pancreatic cancer specialist at the University of Colorado who was not involved in the study, calls the results "real, important, and a beginning." He would like to see the drug tested earlier, in patients whose tumors can still be removed by surgery, and in combination with immunotherapy. Three such trials are already recruiting; details are posted at www.harbortrials.org.

There is also the matter of price. Tidewater has not announced one, but comparable targeted cancer pills cost between $18,000 and $26,000 a month in the United States, and Wall Street analysts expect velorasib to land near the top of that range. The Food and Drug Administration has granted the application priority review, with a decision due by February 12, 2027.

Brzezinski, for his part, is not following the regulatory calendar. His most recent scan, in May, showed the primary tumor at 1.9 centimeters and the liver spots too small to measure. He knows what the curves on Dr. Nwosu's slides imply about the months ahead, and he has decided to treat the information the way he treated forty-one years of Lake Erie weather forecasts.

"You look at it, you take a jacket, and you go out anyway," he says. "They told me under a year. I've got a grandson who starts kindergarten in September. I intend to be standing at that bus stop with a thermos of coffee, embarrassing him."

## Seven Days, Two Deserts, One Line on the Map

The first thing you learn driving south out of Albuquerque on Interstate 25 is that the sky does most of the work. The land along the Rio Grande is the color of a paper bag, the mountains stand off at a polite distance, and overhead, in late October, is a blue so deep and so uninterrupted that by the second hour you stop reaching for the visor and simply surrender. My wife, Nadia, and I had seven days, a rented Subaru with Colorado plates, a cooler, and a loose plan to make a loop through southern New Mexico, across the border into Chihuahua, and home by way of Arizona. We covered 1,340 miles. We could have used a month.

Day one was for getting our bearings and for lunch, which in this part of the world means green chile. In Hatch, a farm town of about 1,600 people that bills itself as the chile capital of the world, the harvest was just ending, and outside every store on Franklin Street a steel-mesh drum turned over a propane flame, roasting forty-pound sacks for $35 apiece. The smell is smoky, sweet, and faintly like a tire fire, and it gets into your clothes. We ate cheeseburgers buried in the stuff at a counter where the waitress, Yolanda, asked whether we wanted it hot or extra hot, and then, looking us over, brought the hot.

We spent that night in Las Cruces and the next morning at White Sands National Park, where 275 square miles of gypsum dunes roll away as bright as a snowfield, and where children sled down the slopes on plastic saucers bought at the gift shop. Walk twenty minutes off the loop road and the only sounds are wind and your own breathing. The sand is cool underfoot even at noon. A ranger named Thomas Begay told us to come back at sunset, when the dunes go pink and then lavender, and I'm sure he was right, though by then we were two hours down the road and had to take his word for it.

The crossing was the part our friends had worried about. We chose the small port of entry at Columbus, New Mexico, opposite the town of Puerto Palomas, three miles south of the spot where Pancho Villa's men raided the United States in March 1916. It took nineteen minutes. A Mexican customs officer glanced into the cooler, and at a window a few yards on, a clerk stamped our tourist cards and issued the temporary vehicle import permit, which is required beyond the border zone and costs about $60 plus a refundable deposit. We had bought Mexican auto insurance online the night before for $31 a day; American policies are not recognized. Then we were through, driving past dentists' offices and pharmacies and a pink-walled shop the size of a department store, and out into the Chihuahuan Desert on Highway 2, with two hours of creosote flats and one military checkpoint, where a young soldier asked where we were going and waved us on before I had finished my sentence in bad Spanish.

Where we were going was Nuevo Casas Grandes, a ranching and orchard city of 65,000 that few Americans could find on a map, and from there to the two places that make it worth the trip. The first is Paquimé. Between about 1200 and 1450, this was the largest settlement in the region, a trading city of adobe apartment blocks several stories high, with ball courts, a system of stone-lined canals, and pens where its people raised scarlet macaws brought from a thousand miles to the south. What remains are honey-colored walls, waist-high and rounded by six centuries of rain, spread across a terrace above the Casas Grandes River. It is a UNESCO World Heritage Site. On a Tuesday morning we shared it with a school group from Ciudad Juárez and a roadrunner. Admission was 100 pesos, about $5.40.

The second place is Mata Ortiz, a village of adobe houses and cottonwood trees twenty miles farther on, at the end of a road that was dirt until not long ago. Half a century ago it was a fading railroad town. Today some 400 of its 1,200 residents make pottery, by hand, without a wheel, in a style inspired by the shards that turn up around Paquimé, and their work sits in museums in Phoenix, Washington, and Tokyo. There are no galleries to speak of. You walk down the street and people invite you into their kitchens.

In one of them, a potter named Lupita Olivas Rentería was painting a jar the size of a grapefruit with a brush made from a few strands of her granddaughter's hair. The lines, black on cream, were no wider than a thread, and they locked into a pattern of feathers that she carried entirely in her head.

"How long does one take?" Nadia asked.

"This one, four days," she said. "Three to paint. One to be afraid." She meant the firing, which is done outdoors, one pot at a time, under an overturned bucket heaped with dried cow manure. About one in five cracks. She showed us a finished jar and named a price of 1,800 pesos, a little under a hundred dollars. We did not bargain. It rode home wrapped in two sweaters.

We stayed four nights at a guesthouse near the plaza, the Posada de las Guacamayas, where the rooms opened onto a courtyard with a pomegranate tree and breakfast was machaca, dried beef scrambled with eggs and chile, with flour tortillas as thin and wide as a newspaper page. Northern Mexico is flour-tortilla country, cattle country, a place of pickup trucks and cowboy hats that has more in common with West Texas than with the Mexico of beach resorts. One afternoon we drove out to Colonia Juárez, founded by Mormon settlers from Utah in the 1880s, where a red-brick academy and tidy peach orchards look as though they were lifted whole from the Wasatch Front. Another evening the guesthouse's owner, Don Ignacio Terrazas, poured us small glasses of sotol, the local spirit, distilled from a spiky desert plant and tasting of smoke and wet stone. He refused to be paid for it.

"You came all the way here," he said. "Most people are afraid. They read the news. I read the news about your country too, and I still go to El Paso to buy tires."

It is a fair point, and an incomplete one. The State Department advises Americans to reconsider travel to Chihuahua, and there are parts of the state we would not have driven through. We took the usual precautions: we kept to main roads, filled the tank whenever it dropped below half, and never drove after dark. In four days we encountered nothing more alarming than a speed bump, which in Mexico is called a tope and which arrives without warning.

We crossed back at Agua Prieta into Douglas, Arizona, on Friday, after a ninety-minute wait in a line worked by men selling churros and windshield shades. From there it was a short climb to Bisbee, an old copper-mining town stacked up the sides of a canyon at 5,500 feet, full of Victorian storefronts, steep staircases, and retired hippies. We slept at a hotel that opened in 1902 and drank coffee the next morning at the edge of the Lavender Pit, a hole 900 feet deep from which a mining company took 86 million tons of ore.

The last day was the long one: Tombstone, where we did not stop; Tucson, where we did, for Sonoran hot dogs wrapped in bacon at a stand on South 12th Avenue; and then the haul east on Interstate 10 and back up through Hatch, nearly 600 miles in all. We reached Albuquerque at 10:50 p.m. with a cracked windshield, a sack of roasted chile thawing in the cooler, and one small jar, unbroken.

It sits on the bookshelf now. Every few days one of us picks it up, turns it over, and looks for the place where the pattern begins. We haven't found it yet.

## Harlow & Finch Files for Chapter 11, With a Rival Waiting at the Door

COLUMBUS, Ohio — Harlow & Finch Inc., the home-goods chain whose blue-and-white stores anchored suburban shopping centers for nearly half a century, filed for Chapter 11 bankruptcy protection on Monday and said it had agreed to sell the bulk of its business to Tamarack Brands Corp. for $412 million, a deal that would keep roughly two-thirds of its 388 stores open and eliminate about 4,000 jobs.

The filing, made shortly after 6 a.m. in U.S. Bankruptcy Court for the District of Delaware, caps a two-year slide for a retailer that once sold more bath towels than any other company in the country. Harlow & Finch listed assets of $1.1 billion and liabilities of $1.86 billion, including $940 million owed to a group of lenders led by Kessler Meridian Capital LLC and $213 million owed to suppliers, many of them textile manufacturers in India, Turkey and Vietnam.

"This was not the outcome any of us wanted, but it is the one that gives Harlow & Finch a future," Chief Executive Margaret Castellano said in a statement. "Our stores are open, our website is open, and our associates will continue to be paid." Ms. Castellano, 54, who joined from a grocery chain in 2023 with a mandate to engineer a turnaround, will remain through the sale and then step down, the company said.

Shares of Harlow & Finch, which traded above $40 in 2019, closed Friday at 38 cents. The Nasdaq Stock Market halted trading Monday morning and said it would begin delisting proceedings. Stockholders are expected to receive nothing.

Under the proposed agreement, Minneapolis-based Tamarack, the owner of the Northfield Mercantile and Birch & Bell chains, would serve as the so-called stalking-horse bidder, setting a floor price for a court-supervised auction. Competing offers are due by Jan. 22, and an auction, if one is needed, would be held Jan. 27 in New York. Tamarack would be entitled to a breakup fee of $12.4 million, or 3%, if it is outbid.

Tamarack has committed to operate at least 255 stores under the Harlow & Finch name for a minimum of two years and to offer jobs to "substantially all" employees at those locations, according to court papers. The remaining 133 stores, concentrated in the Southeast and in older enclosed malls, will begin going-out-of-business sales as early as Thursday. The company's 1.2-million-square-foot distribution center in Chillicothe, Ohio, would be retained; a smaller facility in Reno, Nev., would close by the end of March.

"We have admired this brand for a long time," Tamarack Chief Executive Sunil Mehta said in an interview. "The customer still loves it. What she doesn't love is walking into a store where a third of the shelves are empty because vendors have stopped shipping. That is a balance-sheet problem, not a brand problem, and a balance-sheet problem can be fixed."

Mr. Mehta said Tamarack plans to invest about $90 million over three years in store remodels and in replacing Harlow & Finch's inventory software, which he described as "held together with duct tape." He declined to say whether the Columbus headquarters, where about 850 people work, would remain open.

Founded in 1978 by brothers-in-law Arthur Harlow and Stanley Finch in a former shoe store in Dayton, the company grew through the 1990s on a simple formula: brand-name sheets, cookware and small appliances, stacked to the ceiling and discounted with coupons that arrived in mailboxes by the tens of millions. At its peak in 2017 it operated 611 stores in 44 states and reported revenue of $5.3 billion.

The formula aged badly. Shoppers migrated online, where Harlow & Finch was slow to follow, and to big-box discounters that undercut it on price. A 2021 push into private-label goods, intended to lift profit margins, instead alienated customers who had come for familiar names. Then came the debt: in 2019, under pressure from the activist investor Bellweather Partners, the board borrowed $700 million, largely to buy back stock at an average price of $31 a share.

"They spent the better part of a billion dollars purchasing their own shares at eighty times what those shares are worth today," said DeShawn Carter, a managing director at the retail consulting firm Albright Coyle. "That money could have rebuilt the supply chain twice over. Instead it's just gone."

Revenue for the fiscal year ended Jan. 31 fell to $2.9 billion, and the company lost $318 million. Sales at stores open at least a year dropped 14.6% in the third quarter, the eleventh consecutive quarterly decline. In a declaration filed with the court, Chief Financial Officer Raymond Okafor-Hughes said the company had $46 million in cash as of Friday and would have been unable to make a $58 million interest payment due Dec. 31.

To fund operations during the bankruptcy, Harlow & Finch has lined up $175 million in debtor-in-possession financing from its existing lenders at an interest rate of 11.5%. U.S. Bankruptcy Judge Eleanor M. Strickland is scheduled to consider the loan, along with routine requests to keep paying wages and honoring gift cards, at a hearing Tuesday at 2 p.m. in Wilmington.

Not everyone is satisfied. A lawyer for an informal group of suppliers said the proposed timetable, which calls for the sale to close by Feb. 12, was far too fast and appeared designed to benefit the lenders at the expense of unsecured creditors, who under the current plan would recover an estimated 4 to 9 cents on the dollar.

"Less than six weeks to market a company of this size, over the holidays, is not a process, it's a foregone conclusion," said the lawyer, Catherine Leung of Whitcomb, Arias & Leung LLP. "Our clients shipped goods in good faith as recently as October. We intend to ask the court for more time and a much closer look at what the board knew and when."

Landlords, too, are bracing. Harlow & Finch leases all of its stores, and bankruptcy law allows it to walk away from unprofitable leases with limited penalties. Pinnacle Realty Trust, which counts the chain as a tenant at 41 shopping centers, said in a securities filing that Harlow & Finch accounted for 1.8% of its annual rent.

For employees, the news arrived by email at 6:15 a.m. Lorraine Pacheco, who has managed the Harlow & Finch in Beavercreek, Ohio, for 19 years, said she read the message twice in her driveway and then went in to open the store.

"My store's on the keep list, thank God," Ms. Pacheco, 58, said. "But I've got friends in Knoxville and Macon who found out today they've got maybe ten weeks. You train these people, you go to their weddings. And we're supposed to smile and sell candles through Christmas."

Workers at closing stores will receive severance of one week's pay for each year of service, capped at eight weeks, provided they stay through the liquidation, the company said. The United Retail Workers Local 1407, which represents about 600 warehouse employees in Chillicothe, said it would seek a seat on the official creditors' committee.

Customers will see little immediate change. Gift cards will be honored through at least March 1, and returns will be accepted under existing policies at stores that remain open. Coupons, the company's signature, will no longer be accepted at closing locations once liquidation sales begin. Information for customers and creditors is available at www.harlowfinchrestructuring.com or by phone at 1-800-555-0142.

Harlow & Finch is the fourth national retailer to seek bankruptcy protection this year and the largest by store count. Mr. Carter, the consultant, said it is unlikely to be the last.

"Interest rates stayed higher for longer than these balance sheets were built for," he said. "Anybody who borrowed heavily in 2019 or 2021 and has a refinancing coming due in the next eighteen months is having the same conversation right now. Harlow & Finch at least found a buyer who wants to run stores. A lot of them won't."

The case is In re Harlow & Finch Inc., No. 26-11873, U.S. Bankruptcy Court, District of Delaware.

## Low Tide at Savin Hill

The call came in at 5:52 on a Thursday morning in March, and by 6:30 Detective Sergeant Maureen Ferrante was standing on the beach at Savin Hill with a large coffee going cold in her hand, looking at a dead man in a twelve-hundred-dollar overcoat.

The tide was out. That was the only reason anyone had found him; at high water the rocks below the Morrissey Boulevard seawall were covered, and he might have stayed there another day, or gone out past Thompson Island and become the Coast Guard's problem. Instead a woman walking a greyhound had seen a shoe, and then the leg it was attached to, and had called 911.

"Dog's name is Kevin," said Detective Isaiah Baptiste, coming down the sand with his notebook. He was thirty-four, six years in Homicide, raised in Mattapan by a mother who had been a nurse in Port-au-Prince, and he wrote everything down, including the names of dogs. "Owner's a Ms. Siobhan Dooley, lives on Grampian Way. She walks him here every morning at quarter of six. Says he wasn't here yesterday."

"The dog wasn't?"

"The body, Mo."

"I'm kidding. It's early." Ferrante crouched, her knees complaining. She was fifty-one and had been a Boston cop for twenty-seven years, the last eleven of them looking at people in this condition. The man was white, mid-fifties, clean-shaven, with gray hair cut by someone expensive. No wallet. No phone. A wedding ring, and on the left wrist a pale band of skin where a watch had been. "Somebody took the watch and left the ring."

"Ring wouldn't come off, maybe. Cold water, fingers swell."

"Or somebody wanted us to think robbery and didn't want to work that hard." She pointed with her coffee. Behind the right ear, under the hair, there was a small dark hole. No exit wound that she could see. "That's not a mugging. That's a twenty-two, close up, by somebody who's done it before."

The medical examiner's van arrived at seven, and with it Dr. Farida Haidari, who had run the office on Albany Street for three years and did not care for speculation. She took the liver temperature, and flexed the jaw and the fingers.

"Water's forty-one degrees, so don't hold me to this," she said. "Eight to fourteen hours. He wasn't in the harbor long, there's no real wrinkling of the hands. I'd say he went in close to where he is, and he was dead before he did."

"Sometime last night, then. Between five and eleven."

"You said that. I said eight to fourteen hours." Haidari snapped off a glove. "I'll do the post at one o'clock. Bring your own lunch."

They had a name by nine. A Lexus sedan with a parking ticket under the wiper had been sitting since the previous evening in the lot by the Savin Hill Yacht Club, two hundred yards north, and the registration came back to Gregory A. Thibodeau, 56, of 14 Ledgewood Road, Wellesley. The Registry photo matched. So did a missing-persons report, called in to the Wellesley police at 11:40 the night before by his wife.

Baptiste had the rest on his phone within a minute.

"Chief financial officer, Corvane Biosciences. Kendall Square. They make some kind of gene therapy for a muscle disease, it's in trials." He scrolled. "Stock went up sixty percent in January. There's a story here from last week, says the SEC opened an inquiry into the timing of some executive stock sales."

"His?"

"Doesn't say whose."

"It never does." She looked back along the beach toward the gas tank with its rainbow stripes, the expressway already jammed solid beyond it, the Red Line clattering over the bridge. A rich man from Wellesley did not come to Dorchester Bay on a Wednesday night in March for the view. "Somebody asked him to meet. Somebody he knew well enough to park and walk down here in the dark."

They drove to Wellesley in Baptiste's unmarked Ford, out the Pike against the commute, and Ferrante used the twenty-five minutes to call Assistant District Attorney Rachel Abramowitz at the Suffolk County office and tell her what they would need: the phone records first, then the car's navigation data, then whatever Corvane's lawyers would fight hardest to keep.

"I can get you the phone by this afternoon," Abramowitz said. "The company's going to be a different animal. They'll have a white-shoe firm in a conference room before you get through the lobby. If you want emails, I need probable cause that the evidence is actually there, not just a newspaper article and a hunch."

"What if it's a really good hunch?"

"Then write it up really well, Sergeant. Judge Okonkwo is sitting this week, and she reads every word."

The house on Ledgewood Road was a white Colonial with black shutters and a lawn service's sign by the mailbox. Caroline Thibodeau met them at the door herself. She was a tall woman in a gray sweater, with the stillness of someone who has been awake all night rehearsing.

"You found him," she said. It wasn't a question.

"Mrs. Thibodeau, I'm very sorry," Ferrante said, and told her, plainly, the way she had learned to tell it, without the word "unfortunately" and without looking away. The woman sat down on a bench in the front hall. A boy of about sixteen appeared at the top of the stairs, and she said, "Go back up, Owen. I'll be up in a minute," in a voice that nearly held.

In the kitchen, over coffee nobody drank, she told them what she knew. Greg had left the office at five. He had called at 5:20 to say he had a meeting and would be home by eight, and not to wait on dinner. He hadn't said with whom. He had been, for the past month, not himself.

"In what way?" Baptiste asked.

"He wasn't sleeping. He'd started taking calls in the garage." She turned her cup a quarter turn on its saucer. "On Sunday he asked me whether I'd be all right if we had to sell the house. I laughed. I thought he was joking. Greg didn't joke about money."

"Did he mention the SEC inquiry?"

"He said it was nothing to do with him. He said it was about Victor." She looked up. "Victor Salazar. He founded the company. He and Greg have known each other since business school. Twenty-nine years."

"Did your husband own a gun, Mrs. Thibodeau?"

"God, no."

"And where were you yesterday evening, between five and eleven?" Ferrante asked it gently. She had to ask it.

"Here. Owen had a lacrosse scrimmage at the high school until 6:30, and I picked him up. We had pasta. I called Greg's cell at nine and again at ten and it went straight to voicemail." For the first time her face came apart a little. "I had his location on my phone. We all share it, the family. At 7:15 it showed him on Morrissey Boulevard, and I thought, what on earth is in Dorchester? And then it just stopped."

Ferrante and Baptiste did not look at each other. "Do you still have that on your phone? The location history?"

"I took a screenshot. I don't know why."

"I do," Ferrante said. "You're smarter than whoever did this."

Back in the car, Baptiste sat with the engine off and his notebook open on the wheel. "Phone goes dark at 7:15. If the doctor's right, he's dead by ten at the outside. Salazar?"

"Salazar's a name. So far that's all he is." Ferrante's own phone buzzed: a text from the crime lab at Schroeder Plaza. The Lexus had been wiped down, door handles and wheel, but the tech had pulled a partial palm print from the underside of the trunk lid, and one more thing. The passenger seat had been pushed all the way back. Gregory Thibodeau was five foot eight.

"He didn't go to that beach by himself," she said. "Somebody tall rode with him. Then that somebody walked out, and there's a camera on the yacht club and another one at the T station."

"So we go pull video."

"We go to Kendall Square first." She buckled her seat belt. "I want to see how tall Victor Salazar is."

## The Bottom of the Pot

My grandmother measured rice with a blue teacup that had lost its handle sometime during the Reagan administration. One cup per person, and one for the pot. She measured water with her index finger, resting the tip on the surface of the rice and pouring until it reached the first knuckle. She measured salt in the hollow of her palm, saffron by the pinch, and time by smell. In thirty years I never saw her consult a recipe, a clock, or a measuring spoon, and when, at twenty-six, I arrived at her apartment in Encino with a notebook and a kitchen scale, she looked at the scale as if I had brought a goat.

"What is this for?"

"So I can write down how much."

"How much is until it's enough," she said. "Sit. Wash the herbs."

Her name was Simin Farahani, and she was born in Shiraz in 1936, the fourth of seven children of a man who sold carpets. We called her Maman Bozorg, which simply means grandmother, though it translates literally as "big mother," a joke that never got old given that she stood four foot eleven in house slippers. She left Iran in February 1979, three weeks after the Shah did, with my grandfather, two teenage sons, a suitcase of photographs, and, wrapped in a nightgown, a copper pot that had belonged to her own mother. They landed in Los Angeles because a cousin had a dry-cleaning business on Ventura Boulevard. She was forty-two. She expected to be home within the year.

She never went back. What she did instead was cook, with a ferocity that I understood only much later as a form of argument. The country had been taken from her; very well, she would rebuild it nightly on a four-burner electric stove. By the time I was old enough to notice, in the early 1990s, there were Persian markets up and down the Valley and along Westwood Boulevard, and she patrolled them like a general inspecting troops, pinching the eggplants, rejecting the first three bunches of parsley on principle, and haggling with a butcher named Mr. Davoodian over lamb shanks in a mixture of Farsi and the English she had learned from daytime television.

I grew up twenty minutes away, in a house where dinner was frequently takeout. My mother, who is from Sacramento and whose own people came from Norway four generations back, is a wonderful person and an indifferent cook, and my father had absorbed the food of his childhood without learning how any of it was made. So on Sundays we drove to Encino, and I ate. Ghormeh sabzi, the dark green stew of herbs, kidney beans, and lamb, soured with dried limes. Fesenjan, chicken simmered in ground walnuts and pomegranate molasses until it turned the color of mahogany. Eggplant mashed with garlic and whey. And always, always the rice, long-grained and fluffy and perfumed, turned out onto a platter so that its golden crust, the tahdig, sat on top like a crown.

Tahdig means "the bottom of the pot." It is the layer of rice that fries against the hot metal while the rest steams above it, and when it is done properly it comes out in a single crisp disk, the color of a new penny, shattering under the spoon. In my family it was the only thing anyone ever fought over. My cousin Kamran once hid a piece in his sock.

I asked her to teach me in the fall of 2014, a few months after my grandfather died. I told myself I was doing it for her, to keep her company. The truth was less generous. I had just moved back to Los Angeles from Chicago after a job and a relationship ended within the same month, and I was living on cereal, and I had started to do the kind of arithmetic about a person's age that you do once and can't undo. She was seventy-eight. Nothing was written down.

So every Thursday at four o'clock, for the better part of two years, I drove to the apartment on Burbank Boulevard and stood at her elbow. The early lessons went badly. She cooked the way a pianist plays, without looking at her hands, and she could not slow down enough to explain. I would ask how long to fry the onions, and she would say, "Until they are ready." I would ask how she knew they were ready, and she would look at me with real concern, as though I had asked how she knew when she was hungry.

The scale lasted one afternoon. The notebook survived, but what I wrote in it changed. Instead of quantities I began recording what she looked for. Onions: past golden, toward the brown of a paper bag, forty minutes at least, do not rush. Herbs for ghormeh sabzi: parsley, cilantro, chives, and a much smaller amount of fenugreek, chopped fine and then fried, on their own, until they darken and the kitchen smells like cut grass and then like something deeper. Too much fenugreek and the stew is bitter. How much is too much? "You will make it bitter once," she said, "and then you will know."

I made it bitter twice.

The rice took a year. You wash it in five changes of water, until the water runs clear, and soak it for a few hours with a handful of salt. You boil it hard in a great deal of water, like pasta, for six or seven minutes, and you bite a grain: it should be soft outside with a firm white thread at the center. You drain it. Then oil and a little butter in the bottom of the pot, a spoonful of saffron water, and the rice goes back in, mounded up in a pyramid so the steam can move. You poke holes in it with the handle of a wooden spoon. You wrap the lid in a clean dish towel to catch the condensation, set it on tight, and turn the flame down low. And then for forty-five minutes you do nothing at all, which is the hardest part.

"Listen," she said, the first time, and put her ear near the pot. I thought she was being poetic. She wasn't. There is a sound the rice makes when the crust is forming, a faint steady crackle like a radio between stations, and a different, more urgent sound when it has gone too far. I burned it nine or ten times. I served her tahdig that was pale and greasy, tahdig that stuck and had to be chiseled out in shards, tahdig as black as a hockey puck. She ate some of each and said, every time, "Better."

On a Thursday in March 2016, I set the platter over the pot, held my breath, and flipped it. The rice dropped with a soft thump. I lifted the pot away, and there it was, whole and round and exactly the right color, and I heard myself make a noise I had last made at age nine on a roller coaster.

Maman Bozorg studied it for a moment. She broke off a piece at the edge and chewed.

"More salt in the water next time," she said. Then she patted my cheek, twice, hard, which in our family is the Nobel Prize.

She died in January 2021, at eighty-four, in the middle of a pandemic that would not let us gather to mourn her. My father and I cooked instead, on a video call with eleven relatives in four time zones, each of us at our own stove. I have the copper pot now. I have the blue teacup. I have a notebook full of instructions that would be useless to anyone else: until it smells right, until it sounds right, until it's enough.

Last month my daughter, who is four, dragged a stool to the counter and asked what I was doing. I told her I was washing the rice.

"How many times?" she asked.

"Until the water is clear."

"How do you know when it's clear?"

I started to answer, and stopped, and laughed, because I finally understood the look my grandmother used to give me.

"Sit," I said. "Watch. You'll know."
