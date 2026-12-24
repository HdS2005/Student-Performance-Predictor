export const FIELD_LABEL: Record<string, string> = {
  raised_hands: "Times raised hand in class",
  visited_resources: "Course resources opened",
  announcements_view: "Announcements read",
  discussion: "Discussion posts",
  absence_days: "Days absent",
  parent_survey: "Parent answered the school survey",
  parent_satisfaction: "Parent satisfaction with the school",
  relation: "Parent responsible",
  stage: "School stage",
  grade: "Grade",
  section: "Section",
  topic: "Subject",
  semester: "Semester",
};

export const OPTION_LABEL: Record<string, string> = {
  "Under-7": "Under 7 days", "Above-7": "7 days or more",
  Yes: "Yes", No: "No", Good: "Good", Bad: "Bad",
  Father: "Father", Mum: "Mother",
  F: "First semester", S: "Second semester",
  lowerlevel: "Lower level", MiddleSchool: "Middle school", HighSchool: "High school",
  IT: "IT", Quran: "Quran",
};
export const optionLabel = (o: string) => OPTION_LABEL[o] ?? o;

export const GROUPS: { title: string; fields: string[] }[] = [
  { title: "Participation", fields: ["raised_hands", "visited_resources", "announcements_view", "discussion"] },
  { title: "Attendance and family", fields: ["absence_days", "parent_survey", "parent_satisfaction", "relation"] },
  { title: "Course", fields: ["stage", "grade", "section", "topic", "semester"] },
];

export const DEFAULTS: Record<string, string | number> = {
  raised_hands: 40, visited_resources: 40, announcements_view: 30, discussion: 30,
  absence_days: "Under-7", parent_survey: "Yes", parent_satisfaction: "Good", relation: "Mum",
  stage: "MiddleSchool", grade: "G-07", section: "A", topic: "Math", semester: "F",
};
