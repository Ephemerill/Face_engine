import QtQuick
import "."

Item {
    id: r
    property string icon
    property string label
    property string detail
    default property alias control: ctl.data
    width: parent ? parent.width : 600
    implicitHeight: Math.max(48, txt.implicitHeight + 22)

    Rectangle {   // separator between rows (not above the first)
        visible: r.parent && r.parent.children[0] !== r
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.leftMargin: 50
        anchors.right: parent.right
        height: 1
        color: Theme.separator
    }
    Rectangle {
        id: ic
        x: 14
        anchors.verticalCenter: parent.verticalCenter
        width: 26; height: 26; radius: 7
        color: Theme.accent
        Icon { anchors.centerIn: parent; name: r.icon; size: 16; stroke: 1.8; color: "white" }
    }
    Column {
        id: txt
        anchors.left: ic.right
        anchors.leftMargin: 12
        anchors.right: ctl.left
        anchors.rightMargin: 16
        anchors.verticalCenter: parent.verticalCenter
        spacing: 2
        Text {
            width: parent.width
            text: r.label
            font.family: Theme.font; font.pixelSize: 13
            color: Theme.text
        }
        Text {
            width: parent.width
            visible: r.detail !== ""
            text: r.detail
            wrapMode: Text.WordWrap
            font.family: Theme.font; font.pixelSize: 12
            color: Theme.secondary
            lineHeight: 1.12
        }
    }
    Item {
        id: ctl
        anchors.right: parent.right
        anchors.rightMargin: 14
        anchors.verticalCenter: parent.verticalCenter
        width: childrenRect.width
        height: childrenRect.height
    }
}
