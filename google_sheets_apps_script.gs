/**
 * Google Apps Script Web App for CCTV Face Attendance & Student Directory.
 *
 * Setup (takes 1 minute):
 * 1. Open your Google Sheet -> Extensions -> Apps Script.
 * 2. Delete any existing code and paste this entire file.
 * 3. Click Deploy -> New deployment -> Type: Web app.
 *    - Execute as: Me
 *    - Who has access: Anyone
 * 4. Copy the Web App URL (https://script.google.com/macros/s/.../exec)
 *    and paste it into the "Google Sheets Webhook URL" box on your dashboard!
 */
function doPost(e) {
  try {
    var data = JSON.parse((e && e.postData && e.postData.contents) || "{}");
    var ss = SpreadsheetApp.getActiveSpreadsheet();

    if (data.type === "student") {
      var sSheet = ss.getSheetByName("Students") || ss.insertSheet("Students");
      if (sSheet.getLastRow() === 0) {
        sSheet.appendRow([
          "Name",
          "Roll Number",
          "Date of Birth",
          "Hostel",
          "Branch",
          "Course",
          "Angles",
          "Registered At"
        ]);
      }
      sSheet.appendRow([
        data.name || "",
        data.roll_number || "",
        data.dob || "",
        data.hostel_name || "",
        data.branch || "",
        data.course || "",
        data.angles_captured || "",
        data.registered_at || ""
      ]);
    } else if (data.type === "attendance") {
      var aSheet = ss.getSheetByName("Attendance") || ss.insertSheet("Attendance");
      if (aSheet.getLastRow() === 0) {
        aSheet.appendRow([
          "Name",
          "Roll Number",
          "Branch",
          "Course",
          "Hostel",
          "Date",
          "Time",
          "Camera"
        ]);
      }
      aSheet.appendRow([
        data.name || "",
        data.roll_number || "",
        data.branch || "",
        data.course || "",
        data.hostel_name || "",
        data.date || "",
        data.time || "",
        data.camera || "CCTV"
      ]);
    } else if (data.type === "sync_all") {
      var students = data.students || [];
      var attendance = data.attendance || [];
      var stSheet = ss.getSheetByName("Students") || ss.insertSheet("Students");
      stSheet.clear();
      stSheet.appendRow([
        "Name",
        "Roll Number",
        "Date of Birth",
        "Hostel",
        "Branch",
        "Course",
        "Angles",
        "Registered At"
      ]);
      students.forEach(function(s) {
        stSheet.appendRow([
          s.name || "",
          s.roll_number || "",
          s.dob || "",
          s.hostel_name || "",
          s.branch || "",
          s.course || "",
          s.angles_captured || "",
          s.registered_at || ""
        ]);
      });

      var atSheet = ss.getSheetByName("Attendance") || ss.insertSheet("Attendance");
      atSheet.clear();
      atSheet.appendRow([
        "Name",
        "Roll Number",
        "Branch",
        "Course",
        "Hostel",
        "Date",
        "Time",
        "Camera"
      ]);
      attendance.forEach(function(a) {
        atSheet.appendRow([
          a.name || "",
          a.roll_number || "",
          a.branch || "",
          a.course || "",
          a.hostel_name || "",
          a.date || "",
          a.time || "",
          a.camera || "CCTV"
        ]);
      });
    }

    return ContentService.createTextOutput(
      JSON.stringify({ ok: true })
    ).setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(
      JSON.stringify({ ok: false, error: String(err) })
    ).setMimeType(ContentService.MimeType.JSON);
  }
}
